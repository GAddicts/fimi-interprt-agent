"""Counting chunks: the exact set, when the tail is sampled, and the estimates."""

import numpy as np
import pytest

from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.steps.support import counting
from fimi_interprt_agent.pipeline.steps.support.counting import (
    CountConfig,
    CountedChunk,
    Estimate,
    Totals,
)
from fimi_interprt_agent.pipeline.steps.support.steps import SupportConfig

SETTINGS = CountConfig(exact_depth=3, tail_window=2, min_tail_share=0.5, tail_sample=2)
POOL = np.array([10, 11, 12, 13, 14, 15])
SCORES = np.array([0.1, 0.9, 0.5, 0.7, 0.3, 0.7])


def test_the_exact_set_is_the_top_of_the_pool_and_the_own_clusters():
    found = counting.shortlist(POOL, SCORES, [14, 99], settings=SETTINGS)

    # 13 and 15 tie at 0.7 and keep the pool's order.
    assert found.exact == (11, 13, 15, 14, 99)
    assert dict(found.ranks) == {11: 0, 13: 1, 15: 2, 14: 4}
    assert counting.window(found, settings=SETTINGS) == (13, 15)
    assert (found.tail.tolist(), found.tail_ranks.tolist(), found.tail_size) == (
        [12, 10],
        [3, 5],
        2,
    )


def test_a_pool_no_deeper_than_the_depth_has_no_tail():
    found = counting.shortlist(POOL[:3], SCORES[:3], [], settings=SETTINGS)

    assert found.tail_size == 0
    assert not counting.samples_tail(found, {11, 12, 10}, settings=SETTINGS)


def test_the_tail_is_sampled_from_the_share_stating_in_the_window():
    found = counting.shortlist(POOL, SCORES, [], settings=SETTINGS)

    assert counting.samples_tail(found, {13}, settings=SETTINGS)
    assert not counting.samples_tail(found, {11}, settings=SETTINGS)
    assert counting.samples_tail(found.slim(), {13, 15}, settings=SETTINGS)


# Ten chunks ranked in pool order; six read at most, two ranks a step.
TEN = np.arange(100, 110)
FALLING = np.linspace(1.0, 0.1, 10)
STEPPED = CountConfig(
    exact_depth=6, exact_step=2, tail_window=2, min_tail_share=0.5, tail_sample=2
)


def test_the_first_step_reads_its_ranks_and_the_own_clusters():
    found = counting.shortlist(TEN, FALLING, [108], settings=STEPPED)

    assert (found.depth, found.exact) == (2, (100, 101, 108))
    assert found.deepest == (100, 101, 102, 103, 104, 105, 108)
    assert (found.tail.tolist(), found.ranks[108]) == ([106, 107, 109], 8)


def test_a_narrative_whose_last_ranks_state_too_little_stops_early():
    found = counting.shortlist(TEN, FALLING, [], settings=STEPPED)

    assert not counting.continues(found, set(), settings=STEPPED)
    assert not counting.samples_tail(found, {100, 101}, settings=STEPPED)


def test_a_narrative_whose_last_ranks_state_enough_reads_the_next_step():
    found = counting.shortlist(TEN, FALLING, [103], settings=STEPPED)

    assert counting.continues(found, {101}, settings=STEPPED)
    deeper, new = counting.advance(found, settings=STEPPED)

    # 103 is an own-cluster chunk, read in the first step already.
    assert (deeper.depth, new, deeper.exact) == (4, (102,), (100, 101, 102, 103))
    assert counting.window(deeper, settings=STEPPED) == (102, 103)


def test_a_narrative_read_to_the_depth_samples_the_tail_while_it_still_states():
    found = counting.shortlist(TEN, FALLING, [], settings=STEPPED)
    everything = set(TEN.tolist())
    steps = 0
    while counting.continues(found, everything, settings=STEPPED):
        found, _ = counting.advance(found, settings=STEPPED)
        steps += 1

    assert (steps, found.depth) == (2, 6)
    assert counting.samples_tail(found, everything, settings=STEPPED)
    assert not counting.samples_tail(found, {100, 101}, settings=STEPPED)
    halfway, _ = counting.advance(
        counting.shortlist(TEN, FALLING, [], settings=STEPPED), settings=STEPPED
    )
    assert not counting.samples_tail(halfway, everything, settings=STEPPED)


def test_a_window_wider_than_a_step_is_refused():
    with pytest.raises(ValueError, match="exact_step"):
        CountConfig(exact_step=100, tail_window=101)


def test_the_tail_sample_is_drawn_without_replacement_and_kept_by_rank():
    # With 14 in an own cluster, the tail holds two chunks: all are taken.
    found = counting.shortlist(POOL, SCORES, [14], settings=SETTINGS)
    small = CountConfig(exact_depth=2, tail_window=1, tail_sample=2)
    deeper = counting.shortlist(POOL, SCORES, [], settings=small)

    assert counting.draw_tail(
        found, settings=SETTINGS, rng=np.random.default_rng(0)
    ) == [
        (12, 3),
        (10, 5),
    ]
    drawn = counting.draw_tail(deeper, settings=small, rng=np.random.default_rng(0))
    assert len(drawn) == 2
    assert [rank for _, rank in drawn] == sorted(rank for _, rank in drawn)
    assert {row for row, _ in drawn} <= set(deeper.tail.tolist())


def test_the_wilson_interval_holds_the_share_and_stays_in_bounds():
    low, high = counting.wilson(10, 100)

    assert (low, high) == pytest.approx((0.0552, 0.1744), abs=1e-4)
    assert counting.wilson(0, 10)[0] == 0.0
    assert counting.wilson(10, 10)[1] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no interval"):
        counting.wilson(0, 0)


def _chunk(chunk, parent, *, states, confirmed=None, asked=None, sampled=False):
    return CountedChunk(
        chunk=chunk,
        parent=parent,
        sampled=sampled,
        states=states,
        asked=confirmed is not None if asked is None else asked,
        confirmed=confirmed,
    )


def test_when_every_yes_chunk_is_confirmed_or_not_the_counts_are_outright():
    reads = [
        _chunk("c1", "m1", states=True, confirmed=True),
        _chunk("c2", "m1", states=True, confirmed=False),
        _chunk("c3", "m2", states=True, confirmed=True),
        _chunk("c4", "m3", states=False),
    ]

    totals = counting.count_totals(reads, tail_chunks=50)

    assert (totals.yes_chunks, totals.yes_parents) == (3, 2)
    assert totals.chunks_exact == Estimate.counted(2)
    assert totals.parents_exact == Estimate.counted(2)
    assert (totals.estimated, totals.chunks_tail, totals.parents_total) == (
        False,
        None,
        2,
    )


def test_a_confirmation_sample_scales_the_yes_chunks_and_yes_parents():
    # Ten yes chunks, two per message; System 2 read four of them.
    asked = {"c0": True, "c1": False, "c2": True, "c4": False}
    reads = [
        _chunk(
            f"c{i}", f"p{i // 2}", states=True, confirmed=asked.get(f"c{i}"), asked=None
        )
        for i in range(10)
    ]

    totals = counting.count_totals(reads, tail_chunks=0)

    # Two of four chunks confirm: 5 of 10. Of the parents read, p0, p1 and p2,
    # p0 and p1 have a confirmed chunk: 2/3 of the 5 yes parents.
    low, high = counting.wilson(2, 4)
    assert (totals.chunks_exact.value, totals.chunks_exact.low) == (5.0, 10 * low)
    assert totals.chunks_exact.high == pytest.approx(10 * high)
    low, high = counting.wilson(2, 3)
    assert totals.parents_exact.value == pytest.approx(5 * 2 / 3)
    assert (totals.parents_exact.low, totals.parents_exact.high) == pytest.approx(
        (5 * low, 5 * high)
    )
    assert (totals.confirmed_parents, totals.estimated) == (2, True)


def test_the_tail_scales_system_ones_yes_share_by_the_confirmed_share():
    reads = [
        _chunk("c1", "m1", states=True, confirmed=True),
        _chunk("s1", "m9", states=True, confirmed=True, sampled=True),
        _chunk("s2", "m1", states=True, confirmed=False, sampled=True),
        _chunk("s3", "m2", states=False, sampled=True),
        _chunk("s4", "m3", states=None, sampled=True),
    ]

    totals = counting.count_totals(reads, tail_chunks=300)

    # System 1: two of three answered say yes; System 2 confirms one of two.
    assert (totals.tail_answered, totals.tail_yes, totals.tail_confirmed) == (3, 2, 1)
    assert totals.chunks_tail is not None and totals.parents_tail is not None
    assert totals.chunks_tail.value == pytest.approx(300 * 2 / 3 * 1 / 2)
    (low_1, high_1), (low_2, high_2) = counting.wilson(2, 3), counting.wilson(1, 2)
    assert (totals.chunks_tail.low, totals.chunks_tail.high) == pytest.approx(
        (300 * low_1 * low_2, 300 * high_1 * high_2)
    )
    # The confirmed tail chunk's message m9 is new: one per confirmed chunk.
    assert totals.parents_tail.value == pytest.approx(100)
    assert totals.parents_total == pytest.approx(1 + 100)


def test_a_tail_sample_with_no_yes_chunk_estimates_none_but_bounds_it():
    totals = counting.count_totals(
        [_chunk("s1", "m1", states=False, sampled=True)], tail_chunks=10
    )

    assert totals.chunks_tail is not None and totals.parents_tail is not None
    assert (totals.chunks_tail.value, totals.parents_tail.value) == (0.0, 0.0)
    assert totals.chunks_tail.high > 0


SAMPLED = CountConfig(confirm_sample=30)
FIFTY = [f"e{i:02}" for i in range(40)], [f"t{i}" for i in range(10)]


def test_every_yes_family_is_confirmed_without_a_sample_size_or_below_it():
    exact, tail = FIFTY
    rng = np.random.default_rng(0)

    unbounded = counting.draw_confirmations(
        exact, tail, settings=CountConfig(confirm_sample=None), rng=rng
    )
    few = counting.draw_confirmations(exact[:5], tail[:5], settings=SAMPLED, rng=rng)

    assert unbounded == (exact, tail)
    assert few == (exact[:5], tail[:5])


def test_the_confirmation_sample_splits_in_proportion_and_repeats_with_its_seed():
    exact, tail = FIFTY

    first = counting.draw_confirmations(
        exact, tail, settings=SAMPLED, rng=np.random.default_rng(3)
    )
    again = counting.draw_confirmations(
        exact, tail, settings=SAMPLED, rng=np.random.default_rng(3)
    )

    assert (len(first[0]), len(first[1])) == (24, 6)
    assert first == again
    assert first[0] == sorted(first[0]) and set(first[0]) <= set(exact)


def test_each_part_with_a_yes_family_gets_at_least_one_confirmation():
    exact, tail = [f"e{i:02}" for i in range(59)], ["t0"]

    from_exact, from_tail = counting.draw_confirmations(
        exact, tail, settings=SAMPLED, rng=np.random.default_rng(0)
    )
    only_tail = counting.draw_confirmations(
        [],
        [f"t{i:02}" for i in range(40)],
        settings=SAMPLED,
        rng=np.random.default_rng(0),
    )

    assert (len(from_exact), from_tail) == (29, ["t0"])
    assert (len(only_tail[0]), len(only_tail[1])) == (0, 30)


def test_more_confirmations_than_the_limit_may_take_are_refused():
    support = SupportConfig(max_confirm_calls=60)

    counting.check_confirm_bound(2, counts=SAMPLED, support=support)
    counting.check_confirm_bound(
        5, counts=CountConfig(confirm_sample=None), support=support
    )
    with pytest.raises(ConfigError, match=r"chunk_naming\.confirm_sample"):
        counting.check_confirm_bound(3, counts=SAMPLED, support=support)


def test_counting_beyond_the_decisions_limit_is_refused():
    counts, support = CountConfig(tail_sample=10), SupportConfig(max_decisions=100)

    counting.check_count(50, 4, spent=10, counts=counts, support=support)
    with pytest.raises(ConfigError, match=r"support\.max_decisions"):
        counting.check_count(50, 4, spent=11, counts=counts, support=support)


def _totals(parents_exact, confirmed_parents):
    return Totals(
        yes_chunks=10,
        yes_parents=5,
        confirmed_chunks=confirmed_parents,
        confirmed_parents=confirmed_parents,
        chunks_exact=Estimate(parents_exact, 0.0, 10.0),
        parents_exact=Estimate(parents_exact, 0.0, 5.0),
        tail_chunks=0,
        tail_answered=0,
        tail_yes=0,
        tail_confirm_answered=0,
        tail_confirmed=0,
        chunks_tail=None,
        parents_tail=None,
    )


def test_a_counted_narrative_is_selected_from_its_parents_estimate():
    settings = SupportConfig(min_support_texts=3)

    # One confirmed parent read in a sample can stand for 3.3 parents.
    assert counting.judge_count(_totals(3.3, 1), settings=settings).status == (
        "selected"
    )
    review = counting.judge_count(_totals(2.0, 2), settings=settings)
    assert (review.status, review.reason) == ("review", "low_support")


def test_a_narrative_with_no_confirmed_parent_is_unsupported_whatever_its_estimate():
    settings = SupportConfig(min_support_texts=3)

    assert counting.judge_count(_totals(4.0, 0), settings=settings).status == (
        "unsupported"
    )


def test_a_tail_window_deeper_than_the_depth_is_refused():
    with pytest.raises(ValueError, match="exact_depth"):
        CountConfig(exact_depth=10, exact_step=20, tail_window=11)


def test_a_topic_pool_holds_the_rows_of_the_chunks_whose_message_is_on_it():
    ids = ["k0", "k1", "k2", "k3"]
    parents = {"k0": "m1", "k1": "m2", "k2": "m1", "k3": "m3"}
    topics = {"m1": "prices", "m2": "weather", "m3": None}

    pools = counting.topic_pools(ids, parents, topics)

    assert {t: rows.tolist() for t, rows in pools.items()} == {
        "prices": [0, 2],
        "weather": [1],
    }
    assert counting.pool_of(pools, {"weather", "prices", "sports"}).tolist() == [
        0,
        1,
        2,
    ]
    assert counting.pool_of(pools, {"sports"}).tolist() == []

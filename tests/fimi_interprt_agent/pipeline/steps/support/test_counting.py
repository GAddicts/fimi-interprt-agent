"""Counting chunks: the exact set, when the tail is sampled, and the estimates."""

import numpy as np
import pytest

from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.steps.support import counting
from fimi_interprt_agent.pipeline.steps.support.counting import CountConfig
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


PARENTS = {"c1": "m1", "c2": "m1", "c3": "m2", "s1": "m1", "s2": "m3", "s3": "m4"}


def test_without_a_sample_the_totals_are_the_exact_counts():
    totals = counting.count_totals(
        ["c1", "c2", "c3"], None, tail_chunks=50, parents=PARENTS
    )

    assert (totals.chunks_exact, totals.parents_exact, totals.estimated) == (
        3,
        2,
        False,
    )
    assert (totals.chunks_total, totals.parents_total) == (3, 2)
    assert totals.chunks_tail is None


def test_the_tail_estimate_scales_the_confirmed_share_and_its_new_parents():
    sample = {"s1": True, "s2": True, "s3": False, "s4": None}
    totals = counting.count_totals(
        ["c1", "c3"], sample, tail_chunks=300, parents=PARENTS | {"s4": "m9"}
    )

    # Two of three answered confirm: 200 of 300; one of their two parents is new.
    assert (totals.tail_answered, totals.tail_confirmed) == (3, 2)
    assert totals.chunks_tail is not None and totals.parents_tail is not None
    assert totals.chunks_tail.value == pytest.approx(200)
    low, high = counting.wilson(2, 3)
    assert (totals.chunks_tail.low, totals.chunks_tail.high) == pytest.approx(
        (low * 300, high * 300)
    )
    assert totals.parents_tail.value == pytest.approx(100)
    assert totals.parents_tail.high == pytest.approx(high * 150)
    assert totals.parents_total == pytest.approx(2 + 100)


def test_a_sample_with_no_confirmed_chunk_estimates_no_parents():
    totals = counting.count_totals([], {"s1": False}, tail_chunks=10, parents=PARENTS)

    assert totals.chunks_tail is not None and totals.parents_tail is not None
    assert (totals.chunks_tail.value, totals.parents_tail.value) == (0.0, 0.0)
    assert totals.chunks_tail.high > 0


def test_counting_beyond_the_decisions_limit_is_refused():
    counts, support = CountConfig(tail_sample=10), SupportConfig(max_decisions=100)

    counting.check_count(50, 4, spent=10, counts=counts, support=support)
    with pytest.raises(ConfigError, match=r"support\.max_decisions"):
        counting.check_count(50, 4, spent=11, counts=counts, support=support)


def test_a_counted_narrative_is_selected_from_enough_confirmed_parents():
    settings = SupportConfig(min_support_texts=3)

    assert counting.judge_count(3, settings=settings).status == "selected"
    assert counting.judge_count(0, settings=settings).status == "unsupported"
    review = counting.judge_count(2, settings=settings)
    assert (review.status, review.reason) == ("review", "low_support")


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


@pytest.mark.parametrize(
    ("verdict", "confirmed", "value"),
    [
        (None, None, None),
        ("unrelated", None, False),
        ("disputes", None, False),
        ("states", True, True),
        ("states", False, False),
        ("states", None, None),
    ],
)
def test_a_sampled_chunk_counts_from_both_systems_answers(verdict, confirmed, value):
    assert counting.sample_value(verdict, confirmed=confirmed) is value

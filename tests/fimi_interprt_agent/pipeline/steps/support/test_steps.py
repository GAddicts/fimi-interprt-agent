"""Support rules: verdicts from passages, the decisions limit, cover and statuses."""

from datetime import UTC, datetime

import pytest

from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.models.decisions.asking import Answer
from fimi_interprt_agent.pipeline.models.decisions.base import Decision
from fimi_interprt_agent.pipeline.steps.sampling.passages import Passage
from fimi_interprt_agent.pipeline.steps.support import steps
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Judgement,
    Kind,
    MessageInfo,
    SupportConfig,
    Unit,
)

SETTINGS = SupportConfig(
    min_support_texts=3,
    overlap_penalty=0.5,
    min_gain=2,
    redundant_share=0.8,
    generic_share=0.5,
)


def _answer(states: float, disputes: float = 0.0) -> Answer:
    probabilities = {
        "states": states,
        "disputes": disputes,
        "unrelated": 1 - states - disputes,
    }
    top = max(probabilities, key=lambda k: probabilities[k])
    return Answer("answered", Decision(top, probabilities, 0.5, 2, 1), "", 0.0)


def _families(prefix: str, n: int, start: int = 0) -> frozenset[str]:
    return frozenset(f"{prefix}{i}" for i in range(start, start + n))


def test_a_long_texts_verdict_is_its_passage_most_likely_to_state_it():
    answers = [
        (Passage(0, 10), _answer(0.2, disputes=0.7)),
        (Passage(10, 20), _answer(0.6)),
        (Passage(20, 30), _answer(0.4)),
    ]

    found = steps.assignment_of("n", "m", answers, settings=SETTINGS)

    assert (found.verdict, found.states, found.passage) == (
        "states",
        0.6,
        Passage(10, 20),
    )
    assert (found.decisions, found.input_tokens) == (3, 6)


def test_a_text_below_the_cutoff_disputes_when_any_passage_disputes():
    answers = [(Passage(0, 5), _answer(0.1, 0.8)), (Passage(5, 9), _answer(0.3))]

    found = steps.assignment_of("n", "m", answers, settings=SETTINGS)

    assert (found.verdict, found.passage) == ("disputes", Passage(5, 9))


def test_states_cutoff_is_inclusive():
    found = steps.assignment_of(
        "n", "m", [(Passage(0, 1), _answer(0.5))], settings=SETTINGS
    )

    assert found.supports


def test_a_text_with_no_answered_passage_has_no_verdict():
    refused = Answer("refused", None, "bio", 0.0)

    found = steps.assignment_of("n", "m", [(Passage(0, 1), refused)], settings=SETTINGS)

    assert (found.status, found.verdict, found.passage) == ("refused", None, None)


def test_decisions_above_the_limit_are_refused_naming_the_setting():
    settings = SupportConfig(max_decisions=100)
    steps.check_decisions(steps.estimate_decisions(10, 10), settings=settings)

    with pytest.raises(ConfigError, match=r"support\.max_decisions"):
        steps.check_decisions(steps.estimate_decisions(10, 11), settings=settings)


def test_cover_takes_the_largest_support_first_and_penalises_overlap():
    support = {
        "a": _families("f", 6),
        "b": _families("f", 4, start=3),
        "c": _families("g", 3),
    }

    picked = steps.select(["a", "b", "c"], support, families=20, settings=SETTINGS)

    # Candidate b covers 1 new and 3 old families: gain 1 - 1.5 is below min_gain.
    assert picked == ["a", "c"]


def test_cover_stops_when_the_best_gain_is_below_min_gain():
    support = {"a": _families("f", 5), "b": _families("f", 4, start=3)}

    picked = steps.select(["a", "b"], support, families=20, settings=SETTINGS)

    # After a, b covers 2 new and 2 old families: gain 1.
    assert picked == ["a"]


def test_equal_gain_goes_to_the_larger_support():
    support = {
        "x": _families("x", 10),
        "lean": _families("p", 3),
        # After x: 4 new minus 0.5 times 2 covered, a gain of 3 like lean's.
        "broad": _families("q", 4) | _families("x", 2),
    }

    picked = steps.select(
        ["x", "lean", "broad"], support, families=40, settings=SETTINGS
    )

    assert picked == ["x", "broad", "lean"]


def test_equal_gain_and_support_goes_to_the_earlier_candidate():
    support = {"first": _families("y", 3), "second": _families("z", 3)}

    picked = steps.select(["second", "first"], support, families=30, settings=SETTINGS)

    assert picked == ["second", "first"]


def test_every_status_and_reason_at_its_boundary():
    support = {
        "kept": _families("k", 5),
        "copy": _families("k", 4) | _families("o", 1),
        "thin": _families("t", 2),
        "spread": _families("s", 4) | _families("k", 2),
        "broad": _families("b", 11),
        "none": frozenset(),
    }
    order = list(support)

    judged = steps.judge(order, support, families=20, settings=SETTINGS)

    assert judged == {
        "kept": Judgement("selected"),
        # 4 of 5 families covered: exactly redundant_share.
        "copy": Judgement("redundant", covered_by="kept"),
        # 2 families, below min_support_texts.
        "thin": Judgement("review", "low_support"),
        "spread": Judgement("selected"),
        # 11 of 20 families is above generic_share.
        "broad": Judgement("review", "too_broad"),
        "none": Judgement("unsupported"),
    }


def test_a_candidate_neither_picked_nor_redundant_is_reviewed_for_low_gain():
    support = {
        "kept": _families("k", 6),
        # 2 new and 2 covered: gain 1, and half covered, below redundant_share.
        "half": _families("k", 2) | _families("n", 2),
    }

    judged = steps.judge(["kept", "half"], support, families=20, settings=SETTINGS)

    assert judged["half"] == Judgement("review", "low_gain")


def test_a_candidate_outside_the_selectable_ones_is_never_selected():
    support = {"kept": _families("k", 6), "other": _families("o", 6)}

    judged = steps.judge(
        ["kept", "other"],
        support,
        families=20,
        settings=SETTINGS,
        selectable={"kept"},
    )

    assert judged == {
        "kept": Judgement("selected"),
        "other": Judgement("review", "low_gain"),
    }


def test_each_kind_is_covered_apart_so_an_event_cannot_crowd_out_a_framing():
    support = {
        "event": _families("k", 10),
        "frame": _families("k", 6) | _families("f", 1),
    }
    kinds: dict[str, Kind] = {"event": "event", "frame": "framing"}

    joint = steps.judge(["event", "frame"], support, families=40, settings=SETTINGS)
    apart = steps.judge_by_kind(
        ["event", "frame"], support, kinds=kinds, families=40, settings=SETTINGS
    )

    assert joint["frame"] == Judgement("redundant", covered_by="event")
    assert apart == {"event": Judgement("selected"), "frame": Judgement("selected")}


def test_the_cover_picks_within_each_kind():
    support = {"event": _families("k", 10), "frame": _families("k", 6)}
    kinds: dict[str, Kind] = {"event": "event", "frame": "framing"}

    picked = steps.select_by_kind(
        ["event", "frame"], support, kinds=kinds, families=40, settings=SETTINGS
    )

    assert picked == ["frame", "event"]


def test_by_default_too_broad_needs_four_fifths_and_redundant_half():
    defaults = steps.SupportConfig()

    assert (defaults.generic_share, defaults.redundant_share) == (0.8, 0.5)


def test_ten_of_twenty_families_is_not_too_broad():
    support = {"half": _families("h", 10)}

    judged = steps.judge(["half"], support, families=20, settings=SETTINGS)

    assert judged["half"] == Judgement("selected")


def test_figures_count_families_messages_clusters_sources_and_earliest_time():
    units = {
        "r1": Unit("r1", ("r1", "m1"), "c1"),
        "r2": Unit("r2", ("r2",), "c2"),
        "r3": Unit("r3", ("r3",), "c2"),
    }
    early = datetime(2026, 1, 1, tzinfo=UTC)
    info = {
        "r1": MessageInfo("c1", "s1", datetime(2026, 2, 1, tzinfo=UTC)),
        "m1": MessageInfo("c1", "s1", early),
        "r2": MessageInfo("c2", "s2", None),
    }
    answers = [_answer(0.9), _answer(0.9), _answer(0.1, 0.8)]
    assignments = [
        steps.assignment_of("n", rep, [(Passage(0, 1), a)], settings=SETTINGS)
        for rep, a in zip(units, answers, strict=True)
    ]

    found = steps.figures(assignments, units, info, families=4, with_sources=True)

    assert (found.families, found.messages, found.disputing) == (2, 3, 1)
    assert (found.clusters, found.sources, found.earliest, found.share) == (
        2,
        2,
        early,
        0.5,
    )
    without = steps.figures(assignments, units, info, families=4, with_sources=False)
    assert without.sources is None


def test_figures_count_texts_in_no_cluster_as_support_but_not_in_the_share():
    units = {"r1": Unit("r1", ("r1",), "c1"), "u1": Unit("u1", ("u1", "u2"))}
    assignments = [
        steps.assignment_of(
            "n", rep, [(Passage(0, 1), _answer(0.9))], settings=SETTINGS
        )
        for rep in units
    ]

    found = steps.figures(assignments, units, {}, families=4, with_sources=False)

    assert (found.families, found.unclustered, found.messages) == (2, 1, 3)
    assert (found.clusters, found.share) == (1, 0.25)


def test_a_texts_failed_passages_are_counted_apart_from_those_asked():
    failed = Answer("failed", None, "timeout", 0.0)
    answers = [(Passage(0, 1), _answer(0.9)), (Passage(1, 2), failed)]

    found = steps.assignment_of("n", "m", answers, settings=SETTINGS)

    assert (found.verdict, found.decisions, found.failed) == ("states", 2, 1)


def test_listed_pairs_group_each_messages_narratives_in_narrative_order():
    candidates = [steps.Candidate("n1", "a", "s"), steps.Candidate("n2", "b", "s")]

    groups = steps.pair_groups([("n2", "m2"), ("n2", "m1"), ("n1", "m2")], candidates)

    assert [
        ([c.id for c in cs], [u.representative_id for u in us]) for cs, us in groups
    ] == [
        (["n1", "n2"], ["m2"]),
        (["n2"], ["m1"]),
    ]


CONFIRMING = SupportConfig(min_support_texts=2, min_confirmed_share=0.5)


@pytest.mark.parametrize(
    ("families", "share", "unconfirmed"),
    [(2, 0.5, False), (1, 0.5, True), (2, 0.49, True), (2, None, False)],
)
def test_a_selected_narrative_is_unconfirmed_below_either_boundary(
    families, share, unconfirmed
):
    confirmed = steps.Confirmed(families=families, messages=families, share=share)

    assert steps.is_unconfirmed(confirmed, settings=CONFIRMING) is unconfirmed


def _pair(rep: str) -> steps.Pair:
    return steps.Pair("n", "bread prices rose", rep, Passage(0, 4))


def test_a_failed_confirm_call_leaves_the_pair_unknown_and_is_counted():
    failed = steps.confirmation_of(_pair("a"), Answer("failed", None, "timeout", 0.0))
    stated = steps.confirmation_of(_pair("b"), _answer(0.9))
    rejected = steps.confirmation_of(_pair("c"), _answer(0.1))

    summary = steps.summarise_confirm(
        [failed, stated, rejected], kinds={"n": "framing"}, elapsed_s=1.0
    )

    assert [c.confirmed for c in (failed, stated, rejected)] == [None, True, False]
    assert (summary.failed, summary.confirmed, summary.not_confirmed) == (1, 1, 1)
    assert summary.confirmed_share == summary.confirmed_share_by_kind["framing"] == 0.5


def test_confirmed_support_counts_families_members_and_the_answered_share():
    found = [
        steps.Confirmation("n", "a", "answered", "states", 1, 1),
        steps.Confirmation("n", "b", "answered", "unrelated", 1, 1),
        steps.Confirmation("n", "c", "failed", None, 0, 0),
    ]

    figures = steps.confirmed_figures(
        found, {"a": ("a", "a2"), "b": ("b",), "c": ("c",)}
    )

    assert figures == {"n": steps.Confirmed(families=1, messages=2, share=0.5)}


def test_more_pairs_to_confirm_than_the_limit_are_refused_naming_the_setting():
    with pytest.raises(ConfigError, match=r"support\.max_confirm_calls"):
        steps.check_confirm_calls(3, settings=SupportConfig(max_confirm_calls=2))

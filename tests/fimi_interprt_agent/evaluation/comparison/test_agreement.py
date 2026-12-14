"""Summaries count outcomes and answer shares; comparisons give agreement and kappa."""

import pytest

from fimi_interprt_agent.evaluation.comparison import agreement
from fimi_interprt_agent.evaluation.comparison.questions import Origin
from fimi_interprt_agent.evaluation.comparison.verdicts import Status, Verdict


def _verdict(
    item: str,
    answer: str,
    *,
    status: Status = "answered",
    origin: Origin = "member",
    elapsed_s=1.0,
):
    answered = status == "answered"
    return Verdict(
        item_id=item,
        cluster_id="c",
        message_id=item,
        origin=origin,
        status=status,
        answer=answer if answered else "",
        confidence=0.5 if answered else None,
        probabilities={},
        input_tokens=10,
        output_tokens=2,
        elapsed_s=elapsed_s,
        detail="",
    )


def _run(*answers: str) -> list[Verdict]:
    return [_verdict(f"i{n}", answer) for n, answer in enumerate(answers)]


def test_summary_counts_outcomes_and_answer_shares_by_origin():
    verdicts = [
        _verdict("a", "states", elapsed_s=1.0),
        _verdict("b", "unrelated", elapsed_s=3.0),
        _verdict("c", "unrelated", origin="outside", elapsed_s=2.0),
        _verdict("d", "", status="refused", elapsed_s=5.0),
        _verdict("e", "", status="failed", origin="outside", elapsed_s=0.5),
    ]

    summary = agreement.summarize(verdicts)

    assert (summary.answered, summary.refused, summary.failed) == (3, 1, 1)
    assert summary.member_answer_shares == {"states": 0.5, "unrelated": 0.5}
    assert summary.outside_answer_shares == {"unrelated": 1.0}
    assert (summary.mean_confidence, summary.median_elapsed_s) == (0.5, 2.0)
    assert (summary.input_tokens, summary.output_tokens) == (50, 10)


def test_identical_varied_answers_agree_fully():
    mine = _run("states", "unrelated", "disputes")

    comparison = agreement.compare(mine, mine)

    assert (comparison.shared, comparison.same_answer_share, comparison.kappa) == (
        3,
        1.0,
        1.0,
    )


def test_opposite_constant_answers_agree_never_with_zero_kappa():
    comparison = agreement.compare(
        _run("unrelated", "unrelated"), _run("states", "states")
    )

    assert (comparison.same_answer_share, comparison.kappa) == (0.0, 0.0)
    assert comparison.pairs == {"unrelated": {"states": 2}}


def test_kappa_matches_known_table():
    # Table: yes/yes 20, yes/no 5, no/yes 10, no/no 15; observed 0.7, chance 0.5.
    mine = ["yes"] * 25 + ["no"] * 25
    theirs = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15

    comparison = agreement.compare(_run(*mine), _run(*theirs))

    assert comparison.kappa == pytest.approx(0.4)


def test_items_not_answered_by_both_are_left_out():
    mine = [_verdict("a", "states"), _verdict("b", "", status="failed")]
    theirs = [_verdict("a", "states"), _verdict("b", "states"), _verdict("c", "x")]

    comparison = agreement.compare(mine, theirs)

    assert comparison.shared == 1


def test_one_same_answer_throughout_leaves_kappa_undefined():
    comparison = agreement.compare(_run("states"), _run("states"))

    assert (comparison.same_answer_share, comparison.kappa) == (1.0, None)

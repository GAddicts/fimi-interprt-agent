"""Naming rules: Wilson intervals, coverage and specificity, pass, best and confirm."""

import pytest

from fimi_interprt_agent.decisions.asking import Answer
from fimi_interprt_agent.decisions.base import Decision
from fimi_interprt_agent.naming import steps
from fimi_interprt_agent.naming.steps import Estimate, NamingConfig, Prompt

SETTINGS = NamingConfig()
PROMPT = Prompt(name="name", text="the system prompt", version="abc")


def _answer(answer: str) -> Answer:
    decision = Decision(answer, {answer: 1.0}, 1.0, input_tokens=0, output_tokens=0)
    return Answer("answered", decision, "", 0.0)


def _point(share: float) -> Estimate:
    return Estimate(share=share, low=share, high=share, count=10)


def test_wilson_interval_matches_known_values():
    estimate = steps.wilson(8, 10)

    assert estimate.share == 0.8
    assert (estimate.low, estimate.high) == (
        pytest.approx(0.4902, abs=1e-4),
        pytest.approx(0.9433, abs=1e-4),
    )
    assert estimate.count == 10


def test_wilson_of_nothing_answered_has_no_share():
    assert steps.wilson(0, 0) == Estimate(share=None, low=None, high=None, count=0)


def test_coverage_and_specificity_leave_refused_and_failed_verdicts_out():
    answers = [
        _answer("states"),
        _answer("states"),
        _answer("disputes"),
        _answer("unrelated"),
        Answer("refused", None, "bio", 0.0),
        Answer("failed", None, "timeout", 0.0),
    ]

    assert (steps.coverage(answers).share, steps.coverage(answers).count) == (0.5, 4)
    assert steps.specificity(answers).share == 0.5


def test_candidate_passes_exactly_at_both_thresholds():
    assert steps.passes(_point(0.7), _point(0.8), settings=SETTINGS)
    assert not steps.passes(_point(0.69), _point(0.8), settings=SETTINGS)
    assert not steps.passes(_point(0.7), _point(0.79), settings=SETTINGS)


def test_candidate_without_answered_verdicts_never_passes():
    nothing = steps.wilson(0, 0)

    assert not steps.passes(nothing, _point(1.0), settings=SETTINGS)


def test_best_candidate_has_largest_worse_margin_and_earlier_wins_tie():
    candidates = [
        (_point(0.9), _point(0.75)),
        (_point(0.72), _point(0.82)),
        (_point(0.8), _point(0.82)),
    ]
    # Worse margins: -0.05, then 0.02 twice.

    assert steps.best(candidates, settings=SETTINGS) == 1


def test_confirmation_uses_lower_end_of_interval():
    high_share_wide = Estimate(share=0.8, low=0.69, high=0.9, count=10)
    lower_share_tight = Estimate(share=0.75, low=0.7, high=0.8, count=200)

    assert not steps.confirmed(high_share_wide, settings=SETTINGS)
    assert steps.confirmed(lower_share_tight, settings=SETTINGS)


def test_second_claim_search_is_due_on_failed_confirmation_or_many_disputes():
    assert steps.second_claim_due(passed=False, disputes=0.0, settings=SETTINGS)
    assert steps.second_claim_due(passed=True, disputes=0.2, settings=SETTINGS)
    assert not steps.second_claim_due(passed=True, disputes=0.19, settings=SETTINGS)
    assert not steps.second_claim_due(passed=True, disputes=None, settings=SETTINGS)


def test_requests_put_each_text_in_its_own_numbered_tag_under_the_prompt():
    request = steps.revise_request(
        PROMPT, "The claim.", rejected=["first", "second"], accepted=["third"]
    )

    assert request.system == "the system prompt"
    assert request.user.startswith("Current sentence: The claim.")
    assert '<member n="2">\nsecond\n</member>' in request.user
    assert '<outside n="1">\nthird\n</outside>' in request.user
    assert request.schema["required"] == ["narrative"]


def test_prompt_version_is_twelve_hex_digits_of_its_sha256():
    assert steps.version_of(b"") == "e3b0c44298fc"

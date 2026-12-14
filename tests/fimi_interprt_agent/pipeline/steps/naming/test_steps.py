"""Naming rules: estimates, pass, best and confirm, requests, length and attribution."""

import numpy as np
import pytest

from fimi_interprt_agent.pipeline.models.decisions.asking import Answer
from fimi_interprt_agent.pipeline.models.decisions.base import Decision
from fimi_interprt_agent.pipeline.steps.naming import steps
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    Estimate,
    NamingConfig,
    Prompt,
)

SETTINGS = NamingConfig()
PROMPT = Prompt(name="name", text="the system prompt", version="abc")
PHRASES = steps.parse_phrases(
    "# a comment line\n"
    "\n"
    "propaganda  # a trailing comment\n"
    r"re:\bas\s+[\w\s'-]{1,60}?\bclaims?\b"
    "\n"
)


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


def _revise_request(covered: float, specific: float, **groups):
    return steps.revise_request(
        PROMPT,
        "The claim.",
        covered=steps.wilson(round(covered * 20), 20),
        specific=steps.wilson(round(specific * 10), 10),
        settings=SETTINGS,
        rejected=groups.get("rejected", ["first", "second"]),
        accepted=groups.get("accepted", ["third"]),
    )


def _revise(covered: float, specific: float, **groups) -> str:
    return _revise_request(covered, specific, **groups).user


def test_requests_put_each_text_in_its_own_numbered_tag_under_the_prompt():
    request = _revise_request(0.1, 0.5)

    assert (request.system, request.schema["required"]) == (
        "the system prompt",
        ["narrative"],
    )
    assert request.user.startswith("Current sentence: The claim.")
    assert '<member n="2">\nsecond\n</member>' in request.user
    assert '<outside n="1">\nthird\n</outside>' in request.user


def test_revise_request_for_low_coverage_gives_share_and_count_only_of_coverage():
    user = _revise(0.1, 1.0, accepted=[])

    assert (
        "Coverage is too low: 2 of 20 held-back member messages (10%) state the "
        "sentence; at least 70% must." in user
    )
    assert "Specificity" not in user
    assert "<outside" not in user


def test_revise_request_for_low_specificity_counts_outside_messages_stating_it():
    user = _revise(0.9, 0.6)

    assert (
        "Specificity is too low: 4 of 10 outside messages (40%) state the "
        "sentence; at most 20% may." in user
    )
    assert "Coverage" not in user


def test_revise_request_for_both_failures_states_both():
    user = _revise(0.5, 0.5)

    assert (
        user.count("Coverage is too low"),
        user.count("Specificity is too low"),
    ) == (
        1,
        1,
    )


def test_capped_ids_are_random_sample_in_original_order_only_when_over_cap():
    ids = [f"m{i:02d}" for i in range(40)]
    rng = np.random.default_rng(0)

    sample = steps.capped(ids, cap=30, rng=rng)

    assert (len(sample), len(set(sample)), sample == sorted(sample)) == (30, 30, True)
    assert steps.capped(ids[:5], cap=30, rng=rng) == ids[:5]


def test_word_count_skips_lone_punctuation_and_counts_hyphenated_word_once():
    sentence = f"Pro-government MPs {chr(0x2014)} again - vote, 3 times !"

    assert steps.count_words(sentence) == 6


def test_length_is_ok_between_min_and_max_words_inclusive():
    assert [steps.length_ok(n, settings=SETTINGS) for n in (4, 5, 15, 16)] == [
        False,
        True,
        True,
        False,
    ]


def test_naming_config_rejects_min_words_above_max_words():
    with pytest.raises(ValueError, match="min_words 9 is above max_words 8"):
        NamingConfig(min_words=9, max_words=8)


def test_length_retry_request_repeats_messages_with_sentence_and_its_length():
    first = steps.name_request(PROMPT, ["text one"])

    again = steps.length_retry_request(first, "Too long.", words=20, settings=SETTINGS)

    assert again.user.startswith(first.user)
    assert 'Your previous sentence was: "Too long."' in again.user
    assert "It has 20 words; the sentence must have 5 to 15 words." in again.user
    assert (again.system, again.schema) == (first.system, first.schema)


def test_attribution_retry_request_quotes_matched_wording():
    first = steps.name_request(PROMPT, ["text one"])
    match = steps.AttributionMatch(phrase=PHRASES[1], wording="as Russian units claim")

    again = steps.attribution_retry_request(first, "Kyiv lies.", match)

    assert again.user.startswith(first.user)
    assert 'It contains "as Russian units claim"' in again.user
    assert "Never say who spreads the claim" in again.user


def test_phrase_list_skips_comments_and_blank_lines():
    assert [phrase.line for phrase in PHRASES] == [
        "propaganda",
        r"re:\bas\s+[\w\s'-]{1,60}?\bclaims?\b",
    ]


def test_substring_phrase_matches_case_insensitively_inside_sentence():
    match = steps.attribution("Western PROPAGANDA hides losses", PHRASES)

    assert match is not None
    assert (match.phrase.line, match.wording) == ("propaganda", "PROPAGANDA")


def test_regex_phrase_matches_case_insensitively_and_reports_wording():
    match = steps.attribution("Kyiv shelled the town, As Russian units claim", PHRASES)

    assert match is not None
    assert match.wording == "As Russian units claim"


def test_sentence_without_listed_wording_is_not_flagged():
    assert steps.attribution("Kyiv raises the price of bread", PHRASES) is None


def test_actor_that_is_subject_of_claim_is_flagged_all_the_same():
    match = steps.attribution("Propaganda outlets lost half their audience", PHRASES)

    assert match is not None


def test_invalid_regex_phrase_raises_value_error_naming_its_line():
    with pytest.raises(ValueError, match="line 2"):
        steps.parse_phrases("bots\nre:(unclosed\n")


def test_sentence_check_counts_first_sentence_and_checks_second_too():
    check = steps.check_sentences(
        ["Kyiv raises the price of bread", "Prices rise"],
        phrases=PHRASES,
        settings=SETTINGS,
    )

    assert (check.words, check.length_ok, check.attribution_pattern) == (
        6,
        False,
        None,
    )


def test_prompt_version_is_twelve_hex_digits_of_its_sha256():
    assert steps.version_of(b"") == "e3b0c44298fc"

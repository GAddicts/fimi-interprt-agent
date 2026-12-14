"""Summary rules: the request shows only claim and quotes, and the four checks."""

from fimi_interprt_agent.pipeline.steps.evidence.steps import Quote
from fimi_interprt_agent.pipeline.steps.naming.steps import Prompt, parse_phrases
from fimi_interprt_agent.pipeline.steps.summary import steps
from fimi_interprt_agent.pipeline.steps.summary.steps import (
    SummaryConfig,
    SummaryResult,
)

PHRASES = parse_phrases("propaganda\nre:\\baccording\\s+to\\b\n")


def test_request_shows_the_narrative_and_quotes_without_sources_dates_or_counts():
    quotes = [Quote("n", "a", 0, 4, "Texte original.", 0.9, 1)]

    request = steps.request(
        Prompt("summarise", "sys", "v"),
        "Bread rose.",
        quotes,
        settings=SummaryConfig(max_words=50),
    )

    assert "<narrative>Bread rose.</narrative>" in request.user
    assert '<quote n="1">\nTexte original.\n</quote>' in request.user
    assert ("Source" in request.user, "Date" in request.user) == (False, False)
    assert "two to four sentences, at most 50 words" in request.user


def test_shown_quotes_stop_at_quotes_shown_best_first():
    quotes = [Quote("n", m, 0, 1, "x", 0.9, r) for r, m in ((2, "b"), (1, "a"))]

    shown = steps.shown(quotes, settings=SummaryConfig(quotes_shown=1))

    assert [q.message_id for q in shown] == ["a"]


def _checks(text, *, allowed=frozenset(), max_words=100):
    found = steps.problems(
        text,
        allowed=allowed,
        phrases=PHRASES,
        settings=SummaryConfig(max_words=max_words),
    )
    return [p.check for p in found]


def test_a_summary_over_max_words_fails_the_word_check():
    assert (_checks("one two three", max_words=3), _checks("a b c d", max_words=3)) == (
        [],
        ["words"],
    )


def test_a_summary_with_an_attribution_phrase_fails_that_check():
    assert _checks("Prices rose, according to them.") == ["attribution"]


def test_numbers_must_appear_in_the_narrative_or_quotes():
    allowed = steps.allowed_numbers(["Rates rose on 2026-10-03", "it cost 1,200"])

    assert (
        _checks("On 3 October 2026 it cost 1200.", allowed=allowed),
        _checks("Some 40 people.", allowed=allowed),
    ) == ([], ["numbers"])


def test_source_words_fail_the_source_talk_check_as_whole_words_in_any_case():
    assert (
        _checks("Several Channels say prices rose."),
        _checks("The channeling of funds rose."),
    ) == (["source_talk"], [])


def test_the_source_word_list_is_a_setting():
    found = steps.problems(
        "The posts say so.",
        allowed=frozenset(),
        phrases=(),
        settings=SummaryConfig(source_words=["bloggers"]),
    )

    assert found == []


def test_a_retry_repeats_the_request_with_the_summary_and_its_reasons():
    first = steps.request(Prompt("s", "sys", "v"), "N.", [], settings=SummaryConfig())
    found = steps.problems(
        "x " * 5, allowed=frozenset(), phrases=(), settings=SummaryConfig(max_words=2)
    )

    again = steps.retry_request(first, "the text", found)

    assert again.user.startswith(first.user)
    assert "the text" in again.user
    assert "5 words, more than 2" in again.user


def test_step_figures_count_first_and_kept_failures_and_word_lengths():
    results = [
        SummaryResult("a", "one two three", "ok", (), 2, 0, 0, ("source_talk",)),
        SummaryResult("b", "one", "check_failed", ("words",), 1, 0, 0, ("words",)),
    ]

    figures = steps.summarise(results, elapsed_s=1.0)

    assert (
        figures.first_checks_failed["source_talk"],
        figures.checks_failed["words"],
        figures.median_words,
        figures.max_words,
        figures.retried,
    ) == (1, 1, 2, 3, 1)

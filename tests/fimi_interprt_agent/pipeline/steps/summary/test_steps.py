"""Summary rules: the figures code counts, the request, and the three checks."""

from datetime import UTC, date, datetime

from fimi_interprt_agent.pipeline.steps.evidence.steps import Quote, Supporter
from fimi_interprt_agent.pipeline.steps.naming.steps import Prompt, parse_phrases
from fimi_interprt_agent.pipeline.steps.summary import steps
from fimi_interprt_agent.pipeline.steps.summary.steps import Figures, SummaryConfig
from fimi_interprt_agent.pipeline.steps.support.steps import MessageInfo

PHRASES = parse_phrases("propaganda\nre:\\baccording\\s+to\\b\n")


def _at(day):
    return datetime(2026, 10, day, tzinfo=UTC)


def test_figures_count_every_member_its_sources_days_and_clusters():
    supporters = [
        Supporter("n", "a", ("a", "a2"), 0.9, 0, 1),
        Supporter("n", "b", ("b",), 0.8, 0, 1),
    ]
    info = {
        "a": MessageInfo("c1", "s1", _at(3)),
        "a2": MessageInfo("c1", "s2", _at(1)),
        "b": MessageInfo("c2", "s1", None),
    }

    figures = steps.figures_of(supporters, info)

    assert figures == Figures(3, 2, date(2026, 10, 1), date(2026, 10, 3), 2)


def test_figures_without_sources_or_times_leave_them_unknown():
    figures = steps.figures_of([Supporter("n", "a", ("a",), 0.9, 0, 1)], {})

    assert (figures.sources, figures.first, figures.last) == (None, None, None)


def test_request_shows_the_narrative_figures_and_quotes_with_source_and_date():
    quotes = [Quote("n", "a", 0, 4, "Texte original.", 0.9, 1)]
    shown = steps.shown(
        quotes, {"a": MessageInfo("c", "chan", _at(2))}, settings=SummaryConfig()
    )
    figures = Figures(3, None, None, None, 1)

    request = steps.request(
        Prompt("summarise", "sys", "v"),
        "Bread rose.",
        figures,
        shown,
        settings=SummaryConfig(max_words=50),
    )

    assert "<narrative>Bread rose.</narrative>" in request.user
    assert "Texts that state the narrative: 3" in request.user
    assert "Distinct sources" not in request.user
    assert "Source: chan\nDate: 2026-10-02\nTexte original." in request.user
    assert "at most 50 words" in request.user


def test_shown_quotes_stop_at_quotes_shown_best_first():
    quotes = [Quote("n", m, 0, 1, "x", 0.9, r) for r, m in ((2, "b"), (1, "a"))]

    shown = steps.shown(quotes, {}, settings=SummaryConfig(quotes_shown=1))

    assert [q.message_id for q in shown] == ["a"]


def _checks(text, *, allowed=frozenset(), max_words=200):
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


def test_numbers_must_appear_in_the_figures_or_quotes():
    allowed = steps.allowed_numbers(["First date: 2026-10-03", "it cost 1,200"])

    assert (
        _checks("On 3 October 2026 it cost 1200.", allowed=allowed),
        _checks("Some 40 texts.", allowed=allowed),
    ) == ([], ["numbers"])


def test_a_retry_repeats_the_request_with_the_summary_and_its_reasons():
    first = steps.request(
        Prompt("s", "sys", "v"),
        "N.",
        Figures(1, None, None, None, 1),
        [],
        settings=SummaryConfig(),
    )
    found = steps.problems(
        "x " * 5, allowed=frozenset(), phrases=(), settings=SummaryConfig(max_words=2)
    )

    again = steps.retry_request(first, "the text", found)

    assert again.user.startswith(first.user)
    assert "the text" in again.user
    assert "5 words, more than 2" in again.user

"""Summarising: a failed check asks again with the reason; failed calls are kept."""

from attrs import define, field

from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    Writer,
    WriterConfig,
    WriteRequest,
    Written,
)
from fimi_interprt_agent.pipeline.steps.evidence.steps import (
    Narrative,
    Quote,
    Supporter,
)
from fimi_interprt_agent.pipeline.steps.naming.steps import Prompt, parse_phrases
from fimi_interprt_agent.pipeline.steps.summary import loop
from fimi_interprt_agent.pipeline.steps.summary.steps import SummaryConfig


@define
class ListWriter(Writer[WriterConfig]):
    """Writer that returns its summaries in turn; None raises a failure.

    It keeps every request.
    """

    summaries: list[str | None]
    requests: list[WriteRequest] = field(factory=list)

    def write(self, request: WriteRequest) -> Written:
        self.requests.append(request)
        summary = self.summaries[len(self.requests) - 1]
        if summary is None:
            raise WriteFailed("timeout")
        return Written({"summary": summary}, input_tokens=10, output_tokens=5)


NARRATIVE = Narrative("n", "Bread rose.", "selected")
SUPPORTERS = [Supporter("n", "a", ("a",), 0.9, 0, 1)]
QUOTES = [Quote("n", "a", 0, 1, "Bread rose by 5.", 0.9, 1)]


def _run(writer, quotes=QUOTES, retries=2):
    return loop.summarise_one(
        NARRATIVE,
        SUPPORTERS,
        quotes,
        {},
        writer=writer,
        prompt=Prompt("summarise", "sys", "v1"),
        phrases=parse_phrases("propaganda\n"),
        settings=SummaryConfig(retries=retries),
    )


def test_a_summary_that_passes_is_written_in_one_call():
    writer = ListWriter(WriterConfig(kind="list"), ["Bread rose by 5."])

    result, trace = _run(writer)

    assert (result.status, result.text, result.calls) == ("ok", "Bread rose by 5.", 1)
    assert (trace[0].message_ids, trace[0].retry) == (("a",), ())


def test_a_failed_check_asks_again_with_its_reason_and_the_last_text_is_kept():
    writer = ListWriter(
        WriterConfig(kind="list"), ["Bread rose by 7.", "It is propaganda."]
    )

    result, trace = _run(writer, retries=1)

    assert "nor the quotes: 7" in writer.requests[1].user
    assert (result.status, result.text, result.checks_failed) == (
        "check_failed",
        "It is propaganda.",
        ("attribution",),
    )
    assert [t.retry for t in trace] == [(), ("numbers",)]


def test_a_failed_call_is_recorded_and_ends_without_a_summary():
    writer = ListWriter(WriterConfig(kind="list"), [None])

    result, trace = _run(writer)

    assert (result.status, result.text, result.calls) == ("failed", None, 1)
    assert (trace[0].status, trace[0].detail) == ("failed", "timeout")


def test_a_failed_retry_keeps_the_summary_before_it():
    writer = ListWriter(WriterConfig(kind="list"), ["Bread rose by 7.", None])

    result, _ = _run(writer)

    assert (result.status, result.text, result.calls) == (
        "check_failed",
        "Bread rose by 7.",
        2,
    )


def test_a_narrative_without_quotes_is_not_asked():
    writer = ListWriter(WriterConfig(kind="list"), [])

    result, trace = _run(writer, quotes=[])

    assert (result.status, trace, writer.requests) == ("no_quotes", [], [])

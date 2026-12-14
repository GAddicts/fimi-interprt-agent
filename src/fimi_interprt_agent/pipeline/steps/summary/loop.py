"""Write each narrative's summary, asking again with the reason while a check fails."""

import time
from collections.abc import Mapping, Sequence
from typing import Any

from fimi_interprt_agent.pipeline.models.decisions.asking import Status
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    Writer,
    WriteRefused,
)
from fimi_interprt_agent.pipeline.steps.evidence.steps import (
    Narrative,
    Quote,
    Supporter,
)
from fimi_interprt_agent.pipeline.steps.naming.steps import Phrase, Prompt
from fimi_interprt_agent.pipeline.steps.summary import steps
from fimi_interprt_agent.pipeline.steps.summary.steps import (
    Check,
    Problem,
    SummaryConfig,
    SummaryResult,
    SummaryStatus,
    TraceRecord,
)
from fimi_interprt_agent.pipeline.steps.support.steps import MessageInfo


def summarise_one(
    narrative: Narrative,
    supporters: Sequence[Supporter],
    quotes: Sequence[Quote],
    info: Mapping[str, MessageInfo],
    *,
    writer: Writer[Any],
    prompt: Prompt,
    phrases: Sequence[Phrase],
    settings: SummaryConfig,
) -> tuple[SummaryResult, list[TraceRecord]]:
    """Return a narrative's summary and its writer calls.

    A narrative without quotes is not asked. A summary that fails a check is asked
    for again, with the reasons, up to `retries` times; the last one is kept. A
    refused or failed call ends the attempts and keeps the summary before it, if any.
    """
    if not quotes:
        return SummaryResult(narrative.id, None, "no_quotes", (), 0, 0, 0), []
    figures = steps.figures_of(supporters, info)
    shown = steps.shown(quotes, info, settings=settings)
    first = steps.request(prompt, narrative.sentence, figures, shown, settings=settings)
    allowed = steps.allowed_numbers(
        [narrative.sentence, *steps.figure_lines(figures), *(q.text for q in shown)]
    )
    ids = tuple(q.message_id for q in shown)
    trace: list[TraceRecord] = []
    text: str | None = None
    found: list[Problem] = []
    ended: SummaryStatus = "failed"
    for attempt in range(settings.retries + 1):
        if attempt > 0 and not found:
            break
        retry: tuple[Check, ...] = tuple(p.check for p in found)
        request = first if text is None else steps.retry_request(first, text, found)
        start_s = time.perf_counter()
        try:
            written = writer.write(request)
            text = steps.summary_of(written)
        except WriteRefused as err:
            ended = "refused"
            trace.append(
                _record(
                    narrative,
                    prompt,
                    ids,
                    status="refused",
                    detail=err.category,
                    start_s=start_s,
                    retry=retry,
                )
            )
            break
        except WriteFailed as err:
            ended = "failed"
            trace.append(
                _record(
                    narrative,
                    prompt,
                    ids,
                    status="failed",
                    detail=err.reason,
                    start_s=start_s,
                    retry=retry,
                )
            )
            break
        found = steps.problems(
            text, allowed=allowed, phrases=phrases, settings=settings
        )
        trace.append(
            TraceRecord(
                step="summary",
                narrative_id=narrative.id,
                prompt_version=prompt.version,
                message_ids=ids,
                summary=text,
                status="answered",
                detail="",
                checks_failed=tuple(p.check for p in found),
                input_tokens=written.input_tokens,
                output_tokens=written.output_tokens,
                elapsed_s=time.perf_counter() - start_s,
                retry=retry,
            )
        )
    checks: tuple[Check, ...] = tuple(p.check for p in found)
    status: SummaryStatus = ended
    if text is not None:
        status = "check_failed" if checks else "ok"
    result = SummaryResult(
        narrative_id=narrative.id,
        text=text,
        status=status,
        checks_failed=checks,
        calls=len(trace),
        input_tokens=sum(t.input_tokens for t in trace),
        output_tokens=sum(t.output_tokens for t in trace),
    )
    return result, trace


def _record(
    narrative: Narrative,
    prompt: Prompt,
    ids: tuple[str, ...],
    *,
    status: Status,
    detail: str,
    start_s: float,
    retry: tuple[Check, ...],
) -> TraceRecord:
    """Return the record of a call that wrote no summary."""
    return TraceRecord(
        step="summary",
        narrative_id=narrative.id,
        prompt_version=prompt.version,
        message_ids=ids,
        summary=None,
        status=status,
        detail=detail,
        checks_failed=(),
        input_tokens=0,
        output_tokens=0,
        elapsed_s=time.perf_counter() - start_s,
        retry=retry,
    )

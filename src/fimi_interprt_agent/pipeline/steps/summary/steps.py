"""Pure steps of the summary: figures, the writer's request, the checks of a reply."""

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from typing import Any, Literal

from attrs import frozen
from pydantic import Field, NonNegativeInt, PositiveInt

from nuikit.config import Schema

from fimi_interprt_agent.pipeline.models.decisions.asking import Status
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    WriteRequest,
    Written,
)
from fimi_interprt_agent.pipeline.steps.evidence.steps import Quote, Supporter
from fimi_interprt_agent.pipeline.steps.naming import steps as naming_steps
from fimi_interprt_agent.pipeline.steps.naming.steps import Phrase, Prompt
from fimi_interprt_agent.pipeline.steps.support.steps import MessageInfo

type Check = Literal["words", "attribution", "numbers"]
type SummaryStatus = Literal["ok", "check_failed", "refused", "failed", "no_quotes"]

_SUMMARY_STATUSES: tuple[SummaryStatus, ...] = (
    "ok",
    "check_failed",
    "refused",
    "failed",
    "no_quotes",
)
_CHECKS: tuple[Check, ...] = ("words", "attribution", "numbers")
# Statuses of the naming step whose narratives get a summary.
_SUMMARISED_STATUSES = ("selected",)

_SUMMARY_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_DIGITS = re.compile(r"\d+")


class SummaryConfig(Schema):
    """How each selected narrative's summary is written and checked."""

    max_words: PositiveInt = Field(default=200, description="provisional")
    quotes_shown: PositiveInt = Field(
        default=8,
        description="provisional; the writer sees the best quote of up to this "
        "many texts, so evidence keeps this many ranked sentences per narrative",
    )
    retries: NonNegativeInt = Field(
        default=2,
        description="provisional; a summary that fails a check is asked for again "
        "up to this many times with the reason; the last one is kept",
    )


@frozen
class Figures:
    """What code counted of a narrative's support, given to the writer.

    `sources` is None when no member's source is known, `first` and `last` when
    no member's time is.
    """

    texts: int
    sources: int | None
    first: date | None
    last: date | None
    clusters: int


@frozen
class Shown:
    """A quote as the writer sees it, with its source and date when known."""

    message_id: str
    text: str
    source: str | None
    date: date | None


@frozen
class Problem:
    """A check a summary failed, and the reason given to the writer."""

    check: Check
    reason: str


@frozen
class TraceRecord:
    """One writer call for a summary, its quotes by message id only.

    `status` is `answered`, `refused` or `failed`; `detail` holds the refusal
    category or failure reason; `checks_failed` are those of the text written;
    `retry` names the checks that made this call ask again, empty for a first
    call.
    """

    step: Literal["summary"]
    narrative_id: str
    prompt_version: str
    message_ids: tuple[str, ...]
    summary: str | None
    status: Status
    detail: str
    checks_failed: tuple[Check, ...]
    input_tokens: int
    output_tokens: int
    elapsed_s: float
    retry: tuple[Check, ...]


@frozen
class SummaryResult:
    """A narrative's summary, its status and what it cost.

    `text` is the last summary written, None when no call wrote one;
    `checks_failed` are the checks it failed.
    """

    narrative_id: str
    text: str | None
    status: SummaryStatus
    checks_failed: tuple[Check, ...]
    calls: int
    input_tokens: int
    output_tokens: int


def is_summarised(status: str) -> bool:
    """Tell whether a narrative of this naming status gets a summary."""
    return status in _SUMMARISED_STATUSES


def figures_of(
    supporters: Sequence[Supporter], info: Mapping[str, MessageInfo]
) -> Figures:
    """Return a narrative's figures from every member of its supporting families."""
    members = sorted({m for s in supporters for m in s.members})
    known = [info[m] for m in members if m in info]
    sources = {i.source for i in known if i.source is not None}
    days = [i.time.date() for i in known if i.time is not None]
    return Figures(
        texts=len(members),
        sources=len(sources) if sources else None,
        first=min(days) if days else None,
        last=max(days) if days else None,
        clusters=len({i.cluster_id for i in known if i.cluster_id is not None}),
    )


def shown(
    quotes: Sequence[Quote],
    info: Mapping[str, MessageInfo],
    *,
    settings: SummaryConfig,
) -> list[Shown]:
    """Return the best `quotes_shown` quotes, each with its source and date."""
    found = []
    for q in sorted(quotes, key=lambda q: q.rank)[: settings.quotes_shown]:
        known = info.get(q.message_id)
        found.append(
            Shown(
                message_id=q.message_id,
                text=q.text,
                source=None if known is None else known.source,
                date=None if known is None or known.time is None else known.time.date(),
            )
        )
    return found


def figure_lines(figures: Figures) -> list[str]:
    """Return the figures as the lines the writer sees; unknown ones are left out."""
    lines = [f"Texts that state the narrative: {figures.texts}"]
    if figures.sources is not None:
        lines.append(f"Distinct sources of those texts: {figures.sources}")
    if figures.first is not None and figures.last is not None:
        lines.append(f"First date: {figures.first.isoformat()}")
        lines.append(f"Last date: {figures.last.isoformat()}")
    lines.append(f"Clusters the texts fall in: {figures.clusters}")
    return lines


def request(
    prompt: Prompt,
    sentence: str,
    figures: Figures,
    quotes: Sequence[Shown],
    *,
    settings: SummaryConfig,
) -> WriteRequest:
    """Return the request for a summary of at most `max_words` words."""
    tagged = []
    for n, q in enumerate(quotes, start=1):
        meta = []
        if q.source is not None:
            meta.append(f"Source: {q.source}")
        if q.date is not None:
            meta.append(f"Date: {q.date.isoformat()}")
        body = "\n".join([*meta, q.text])
        tagged.append(f'<quote n="{n}">\n{body}\n</quote>')
    lines = "\n".join(figure_lines(figures))
    user = (
        f"<narrative>{sentence}</narrative>\n\n<figures>\n{lines}\n</figures>\n\n"
        + "\n".join(tagged)
        + f"\n\nWrite the summary in English in at most {settings.max_words} words."
    )
    return WriteRequest(system=prompt.text, user=user, schema=_SUMMARY_SCHEMA)


def summary_of(written: Written) -> str:
    """Return the reply's summary, stripped.

    Raises:
        WriteFailed: The reply has no text under `summary`.
    """
    value = written.data.get("summary")
    if not isinstance(value, str) or not value.strip():
        raise WriteFailed("the reply has no text under `summary`")
    return value.strip()


def allowed_numbers(texts: Iterable[str]) -> frozenset[str]:
    """Return the numbers a summary may write, from the texts it was given.

    Each number counts as written and, for a date or a list such as `2026-10-03`,
    each run of digits on its own; leading zeros and separators are ignored.
    """
    found: set[str] = set()
    for text in texts:
        for token in _NUMBER.findall(text):
            found.add(_canonical(token))
            found.update(_canonical(run) for run in _DIGITS.findall(token))
    return frozenset(found)


def _canonical(token: str) -> str:
    return re.sub(r"\D", "", token).lstrip("0") or "0"


def problems(
    text: str,
    *,
    allowed: frozenset[str],
    phrases: Sequence[Phrase],
    settings: SummaryConfig,
) -> list[Problem]:
    """Return the checks `text` fails: length, attribution, numbers not given."""
    found = []
    words = naming_steps.count_words(text)
    if words > settings.max_words:
        found.append(
            Problem("words", f"it has {words} words, more than {settings.max_words}")
        )
    match = naming_steps.attribution(text, phrases)
    if match is not None:
        found.append(
            Problem(
                "attribution",
                f'it contains "{match.wording}", which says who spreads a claim '
                "or frames it",
            )
        )
    unknown = [n for n in _NUMBER.findall(text) if _canonical(n) not in allowed]
    if unknown:
        listed = ", ".join(dict.fromkeys(unknown))
        found.append(
            Problem(
                "numbers",
                f"it has numbers that are in neither the figures nor the quotes: "
                f"{listed}",
            )
        )
    return found


def retry_request(
    request: WriteRequest, text: str, found: Sequence[Problem]
) -> WriteRequest:
    """Return `request` again with the previous summary and why it failed."""
    reasons = "\n".join(f"- {p.reason}" for p in found)
    note = (
        f"Your previous summary was:\n{text}\n\nIt failed these checks:\n{reasons}\n"
        "Write the summary again so that it passes them."
    )
    return WriteRequest(
        system=request.system, user=f"{request.user}\n\n{note}", schema=request.schema
    )


@frozen
class StepFigures:
    """What the summary step wrote and cost.

    `checks_failed` counts the summaries kept that fail each check; `retried`
    counts the narratives that needed more than one call.
    """

    narratives: int
    statuses: Mapping[str, int]
    checks_failed: Mapping[str, int]
    retried: int
    writer_calls: int
    input_tokens: int
    output_tokens: int
    elapsed_s: float


def summarise(results: Sequence[SummaryResult], *, elapsed_s: float) -> StepFigures:
    """Return the figures of the summary step over its narratives."""
    statuses = Counter(r.status for r in results)
    failed = Counter(c for r in results for c in r.checks_failed)
    return StepFigures(
        narratives=len(results),
        statuses={s: statuses[s] for s in _SUMMARY_STATUSES},
        checks_failed={c: failed[c] for c in _CHECKS},
        retried=sum(r.calls > 1 for r in results),
        writer_calls=sum(r.calls for r in results),
        input_tokens=sum(r.input_tokens for r in results),
        output_tokens=sum(r.output_tokens for r in results),
        elapsed_s=elapsed_s,
    )

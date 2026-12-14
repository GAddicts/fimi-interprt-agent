"""Pure steps of the summary: the writer's request and the checks of a reply."""

import re
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal

from attrs import frozen
from pydantic import Field, NonNegativeInt, PositiveInt, StringConstraints

from nuikit.config import Schema

from fimi_interprt_agent.pipeline.models.decisions.asking import Status
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    WriteRequest,
    Written,
)
from fimi_interprt_agent.pipeline.steps.evidence.steps import Quote
from fimi_interprt_agent.pipeline.steps.naming import steps as naming_steps
from fimi_interprt_agent.pipeline.steps.naming.steps import Phrase, Prompt

type Check = Literal["words", "attribution", "numbers", "source_talk"]
type SummaryStatus = Literal["ok", "check_failed", "refused", "failed", "no_quotes"]

_SUMMARY_STATUSES: tuple[SummaryStatus, ...] = (
    "ok",
    "check_failed",
    "refused",
    "failed",
    "no_quotes",
)
_CHECKS: tuple[Check, ...] = ("words", "attribution", "numbers", "source_talk")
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

    max_words: PositiveInt = Field(default=100, description="provisional")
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
    source_words: list[Annotated[str, StringConstraints(min_length=1)]] = Field(
        default=[
            "texts",
            "quotes",
            "sources",
            "channel",
            "channels",
            "outlet",
            "outlets",
            "posts",
            "articles",
        ],
        description="a summary holding one of these as a whole word, in any case, "
        "is asked for again",
    )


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
    `checks_failed` are the checks it failed; `first_checks_failed` those its
    first summary failed.
    """

    narrative_id: str
    text: str | None
    status: SummaryStatus
    checks_failed: tuple[Check, ...]
    calls: int
    input_tokens: int
    output_tokens: int
    first_checks_failed: tuple[Check, ...] = ()


def is_summarised(status: str) -> bool:
    """Tell whether a narrative of this naming status gets a summary."""
    return status in _SUMMARISED_STATUSES


def shown(quotes: Sequence[Quote], *, settings: SummaryConfig) -> list[Quote]:
    """Return the best `quotes_shown` quotes, by rank."""
    return sorted(quotes, key=lambda q: q.rank)[: settings.quotes_shown]


def request(
    prompt: Prompt,
    sentence: str,
    quotes: Sequence[Quote],
    *,
    settings: SummaryConfig,
) -> WriteRequest:
    """Return the request for a summary of at most `max_words` words.

    The writer sees the narrative and the quotes alone: no source, date or count.
    """
    tagged = "\n".join(
        f'<quote n="{n}">\n{q.text}\n</quote>' for n, q in enumerate(quotes, start=1)
    )
    user = (
        f"<narrative>{sentence}</narrative>\n\n{tagged}\n\n"
        f"Write the summary in English: two to four sentences, at most "
        f"{settings.max_words} words."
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
    """Return the checks `text` fails: length, attribution, numbers, source talk."""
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
                "it has numbers that are in neither the narrative nor the quotes: "
                f"{listed}",
            )
        )
    talk = source_talk(text, settings.source_words)
    if talk:
        found.append(
            Problem(
                "source_talk",
                f"it talks about who says the claim ({', '.join(talk)}); state "
                "only what is claimed",
            )
        )
    return found


def source_talk(text: str, words: Sequence[str]) -> list[str]:
    """Return the words of `words` that `text` holds as whole words, in any case."""
    return [
        w
        for w in words
        if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.IGNORECASE)
    ]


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

    `checks_failed` counts the summaries kept that fail each check,
    `first_checks_failed` the first summaries that did; `retried` counts the
    narratives that needed more than one call; `median_words` and `max_words`
    are over the summaries kept, None without any.
    """

    narratives: int
    statuses: Mapping[str, int]
    checks_failed: Mapping[str, int]
    first_checks_failed: Mapping[str, int]
    retried: int
    median_words: float | None
    max_words: int | None
    writer_calls: int
    input_tokens: int
    output_tokens: int
    elapsed_s: float


def summarise(results: Sequence[SummaryResult], *, elapsed_s: float) -> StepFigures:
    """Return the figures of the summary step over its narratives."""
    statuses = Counter(r.status for r in results)
    failed = Counter(c for r in results for c in r.checks_failed)
    first = Counter(c for r in results for c in r.first_checks_failed)
    words = sorted(naming_steps.count_words(r.text) for r in results if r.text)
    return StepFigures(
        narratives=len(results),
        statuses={s: statuses[s] for s in _SUMMARY_STATUSES},
        checks_failed={c: failed[c] for c in _CHECKS},
        first_checks_failed={c: first[c] for c in _CHECKS},
        retried=sum(r.calls > 1 for r in results),
        median_words=statistics.median(words) if words else None,
        max_words=words[-1] if words else None,
        writer_calls=sum(r.calls for r in results),
        input_tokens=sum(r.input_tokens for r in results),
        output_tokens=sum(r.output_tokens for r in results),
        elapsed_s=elapsed_s,
    )

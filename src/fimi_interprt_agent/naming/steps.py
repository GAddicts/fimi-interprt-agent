"""Pure steps of naming a cluster: requests, estimates, and the rules that decide."""

import hashlib
import math
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

from attrs import frozen
from pydantic import Field, NonNegativeInt, PositiveInt

from nuikit.config import Schema

from fimi_interprt_agent.decisions.asking import Answer, Status
from fimi_interprt_agent.sampling import sets
from fimi_interprt_agent.writers.base import WriteFailed, WriteRequest, Written

type Outcome = Literal[
    "confirmed", "two_claims", "low_coverage", "too_small", "refused", "budget"
]

_OUTCOMES: tuple[Outcome, ...] = (
    "confirmed",
    "two_claims",
    "low_coverage",
    "too_small",
    "refused",
    "budget",
)
_NARRATIVE_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {"narrative": {"type": "string"}},
    "required": ["narrative"],
    "additionalProperties": False,
}
_Z_95 = 1.959963984540054


class NamingConfig(Schema):
    """How a cluster's sentence is tested, revised and confirmed; shares are 0 to 1."""

    coverage_threshold: float = Field(
        default=0.7,
        ge=0,
        le=1,
        description=(
            "share of members that must state the sentence: the point estimate on "
            "the revise set, the interval's lower end on the confirm set"
        ),
    )
    specificity_threshold: float = Field(
        default=0.8,
        ge=0,
        le=1,
        description="share of far-set messages that must not state the sentence",
    )
    max_revisions: NonNegativeInt = 2
    dispute_share: float = Field(
        default=0.2,
        ge=0,
        le=1,
        description=(
            "share of confirm-set members disputing the sentence that starts the "
            "second-claim search"
        ),
    )
    second_claim_coverage: float = Field(
        default=0.6,
        ge=0,
        le=1,
        description=(
            "share of the held-out half of rejected members that must state the "
            "second sentence"
        ),
    )
    second_claim_min: PositiveInt = Field(
        default=4, description="fewer rejected members held out: no second sentence"
    )
    max_calls_per_cluster: PositiveInt = Field(
        default=400, description="writer and reader calls together"
    )


@frozen
class Prompt:
    """System prompt of one step; `version` names the file's content."""

    name: str
    text: str
    version: str


@frozen
class Prompts:
    """The system prompts of the three writing steps."""

    name: Prompt
    revise: Prompt
    second_claim: Prompt


@frozen
class Estimate:
    """A share among `count` answered verdicts, with its 95% Wilson interval.

    `share`, `low` and `high` are None when nothing was answered.
    """

    share: float | None
    low: float | None
    high: float | None
    count: int


def version_of(content: bytes) -> str:
    """Return the version of a prompt: the first 12 hex digits of its sha256."""
    return hashlib.sha256(content).hexdigest()[:12]


def name_request(prompt: Prompt, texts: Sequence[str]) -> WriteRequest:
    """Return the request that names the claim of `texts`, one cluster's messages."""
    return WriteRequest(
        system=prompt.text, user=_tagged("message", texts), schema=_NARRATIVE_SCHEMA
    )


def revise_request(
    prompt: Prompt,
    narrative: str,
    *,
    rejected: Sequence[str],
    accepted: Sequence[str],
) -> WriteRequest:
    """Return the request that revises `narrative`.

    `rejected` are member texts a reader judged not to state it, `accepted` outside
    texts a reader judged to state it.
    """
    user = (
        f"Current sentence: {narrative}\n\n"
        f"{_tagged('member', rejected)}\n\n{_tagged('outside', accepted)}"
    )
    return WriteRequest(system=prompt.text, user=user, schema=_NARRATIVE_SCHEMA)


def second_claim_request(
    prompt: Prompt, narrative: str, texts: Sequence[str]
) -> WriteRequest:
    """Return the request that names the claim of members not stating `narrative`."""
    user = f"First sentence: {narrative}\n\n{_tagged('message', texts)}"
    return WriteRequest(system=prompt.text, user=user, schema=_NARRATIVE_SCHEMA)


def _tagged(tag: str, texts: Sequence[str]) -> str:
    return "\n".join(
        f'<{tag} n="{n}">\n{text}\n</{tag}>' for n, text in enumerate(texts, start=1)
    )


def narrative_of(written: Written) -> str:
    """Return the sentence of a reply, stripped.

    Raises:
        WriteFailed: The reply has no non-empty string under `narrative`.
    """
    value = written.data.get("narrative")
    if not isinstance(value, str) or not value.strip():
        raise WriteFailed("the reply has no sentence under `narrative`")
    return value.strip()


def wilson(hits: int, count: int) -> Estimate:
    """Return the share `hits / count` with its 95% Wilson score interval."""
    if count == 0:
        return Estimate(share=None, low=None, high=None, count=0)
    share = hits / count
    z2 = _Z_95**2
    centre = (share + z2 / (2 * count)) / (1 + z2 / count)
    spread = (
        _Z_95
        * math.sqrt(share * (1 - share) / count + z2 / (4 * count**2))
        / (1 + z2 / count)
    )
    return Estimate(
        share=share,
        low=max(0.0, centre - spread),
        high=min(1.0, centre + spread),
        count=count,
    )


def _answers_of(answers: Sequence[Answer]) -> list[str]:
    """Return the answer of each answered verdict; refused and failed ones drop out."""
    return [a.decision.answer for a in answers if a.decision is not None]


def coverage(answers: Sequence[Answer]) -> Estimate:
    """Return the share of answered member verdicts that say `states`."""
    given = _answers_of(answers)
    return wilson(given.count("states"), len(given))


def specificity(answers: Sequence[Answer]) -> Estimate:
    """Return the share of answered outside verdicts that do not say `states`."""
    given = _answers_of(answers)
    return wilson(len(given) - given.count("states"), len(given))


def dispute_share(answers: Sequence[Answer]) -> float | None:
    """Return the share of answered member verdicts that say `disputes`."""
    given = _answers_of(answers)
    return given.count("disputes") / len(given) if given else None


def passes(covered: Estimate, specific: Estimate, *, settings: NamingConfig) -> bool:
    """Return whether both point estimates reach their thresholds.

    An estimate without answered verdicts never passes.
    """
    return _margin(covered, specific, settings=settings) >= 0


def best(
    candidates: Sequence[tuple[Estimate, Estimate]], *, settings: NamingConfig
) -> int:
    """Return the index of the (coverage, specificity) pair with the best worse margin.

    The earlier pair wins a tie.
    """
    margins = [_margin(c, s, settings=settings) for c, s in candidates]
    return margins.index(max(margins))


def _margin(covered: Estimate, specific: Estimate, *, settings: NamingConfig) -> float:
    if covered.share is None or specific.share is None:
        return -math.inf
    return min(
        covered.share - settings.coverage_threshold,
        specific.share - settings.specificity_threshold,
    )


def confirmed(covered: Estimate, *, settings: NamingConfig) -> bool:
    """Return whether the interval's lower end reaches the coverage threshold."""
    return covered.low is not None and covered.low >= settings.coverage_threshold


def second_claim_due(
    *, passed: bool, disputes: float | None, settings: NamingConfig
) -> bool:
    """Return whether to look for a second claim.

    It is due when the confirmation failed or enough members dispute the sentence.
    """
    return not passed or (disputes is not None and disputes >= settings.dispute_share)


type Step = Literal["name", "test", "revise", "confirm", "second_claim", "second_test"]


@frozen
class TraceRecord:
    """One model call: what was shown, by message id only, and what came back.

    A write has `prompt_version` and its sentence in `narrative`; a reading has the
    sentence judged in `narrative` and the verdict in `answer` and `probabilities`.
    `status` is `answered`, `refused` or `failed`; `detail` holds the refusal
    category or failure reason. `candidate` counts the sentences written so far.
    """

    step: Step
    cluster_id: str
    candidate: int
    prompt_version: str
    message_ids: tuple[str, ...]
    narrative: str
    answer: str
    probabilities: Mapping[str, float]
    status: Status
    detail: str
    input_tokens: int
    output_tokens: int
    elapsed_s: float

    @property
    def is_write(self) -> bool:
        return self.step in ("name", "revise", "second_claim")


@frozen
class ClusterResult:
    """How one cluster was named.

    `coverage` is on the confirm set and None unless the cluster reached
    confirmation; `specificity` is the kept sentence's on the far set.
    """

    cluster_id: str
    sampling_status: sets.Status
    outcome: Outcome
    narrative: str | None
    second_narrative: str | None
    coverage: Estimate | None
    specificity: Estimate | None
    dispute_share: float | None
    revisions: int
    trace: tuple[TraceRecord, ...]

    @property
    def model_calls(self) -> int:
        return len(self.trace)

    @property
    def input_tokens(self) -> int:
        return sum(record.input_tokens for record in self.trace)

    @property
    def output_tokens(self) -> int:
        return sum(record.output_tokens for record in self.trace)


@frozen
class Summary:
    """What a naming run found over its clusters.

    The medians are over the clusters that reached confirmation.
    """

    clusters: Mapping[str, int]
    median_coverage: float | None
    median_specificity: float | None
    model_calls: int
    writer_calls: int
    reader_calls: int
    reader_unanswered: int
    input_tokens: int
    output_tokens: int


def summarise(results: Sequence[ClusterResult]) -> Summary:
    """Return the run's figures over `results`."""
    counted = Counter(result.outcome for result in results)
    reached = [result for result in results if result.coverage is not None]
    records = [record for result in results for record in result.trace]
    writes = sum(record.is_write for record in records)
    return Summary(
        clusters={outcome: counted[outcome] for outcome in _OUTCOMES},
        median_coverage=_median(r.coverage for r in reached),
        median_specificity=_median(r.specificity for r in reached),
        model_calls=len(records),
        writer_calls=writes,
        reader_calls=len(records) - writes,
        reader_unanswered=sum(
            not record.is_write and record.status != "answered" for record in records
        ),
        input_tokens=sum(record.input_tokens for record in records),
        output_tokens=sum(record.output_tokens for record in records),
    )


def _median(estimates: Iterable[Estimate | None]) -> float | None:
    shares = [e.share for e in estimates if e is not None and e.share is not None]
    return statistics.median(shares) if shares else None

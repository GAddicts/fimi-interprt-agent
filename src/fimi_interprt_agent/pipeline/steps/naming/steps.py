"""Pure steps of naming a cluster: requests, estimates, and the rules that decide."""

import hashlib
import math
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, Self

import numpy as np
from attrs import frozen
from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from nuikit.config import Schema

from fimi_interprt_agent.pipeline.models.decisions.asking import Answer, Status
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    WriteRequest,
    Written,
)
from fimi_interprt_agent.pipeline.steps.sampling import sets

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
    min_words: PositiveInt = 5
    max_words: PositiveInt = 15
    length_retries: NonNegativeInt = Field(
        default=2,
        description=(
            "per sentence written; the last one is kept even when still off length"
        ),
    )
    max_revise_members: PositiveInt = Field(
        default=30,
        description="more rejected members: a random sample of this many is shown",
    )
    max_revise_outside: PositiveInt = Field(
        default=12,
        description=(
            "more accepted far-set messages: a random sample of this many is shown"
        ),
    )

    @model_validator(mode="after")
    def _words_in_order(self) -> Self:
        if self.min_words > self.max_words:
            raise ValueError(
                f"min_words {self.min_words} is above max_words {self.max_words}; "
                "lower naming.min_words or raise naming.max_words"
            )
        return self


@frozen
class Prompt:
    """System prompt of one step; `version` names the file's content."""

    name: str
    text: str
    version: str


@frozen
class Phrase:
    """One line of the attribution phrase list, as written, and what it matches."""

    line: str
    pattern: re.Pattern[str]


@frozen
class AttributionMatch:
    """The phrase a sentence matched and the wording of the sentence it matched."""

    phrase: Phrase
    wording: str


@frozen
class Prompts:
    """The system prompts of the three writing steps and the attribution phrases."""

    name: Prompt
    revise: Prompt
    second_claim: Prompt
    attribution: tuple[Phrase, ...]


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
    covered: Estimate,
    specific: Estimate,
    settings: NamingConfig,
    rejected: Sequence[str],
    accepted: Sequence[str],
) -> WriteRequest:
    """Return the request that revises `narrative`, saying which test it failed.

    `rejected` are member texts a reader judged not to state it, `accepted` outside
    texts a reader judged to state it; an empty group is left out.
    """
    lines = [f"Current sentence: {narrative}", ""]
    if _below(covered, settings.coverage_threshold):
        lines.append(
            "Coverage is too low: "
            + _stated(covered, "held-back member messages", inverted=False)
            + f"; at least {_percent(settings.coverage_threshold)} must."
        )
    if _below(specific, settings.specificity_threshold):
        lines.append(
            "Specificity is too low: "
            + _stated(specific, "outside messages", inverted=True)
            + f"; at most {_percent(1 - settings.specificity_threshold)} may."
        )
    groups = [
        _tagged(tag, texts)
        for tag, texts in (("member", rejected), ("outside", accepted))
        if texts
    ]
    user = "\n".join(lines) + "".join(f"\n\n{group}" for group in groups)
    return WriteRequest(system=prompt.text, user=user, schema=_NARRATIVE_SCHEMA)


def _below(estimate: Estimate, threshold: float) -> bool:
    return estimate.share is None or estimate.share < threshold


def _stated(estimate: Estimate, what: str, *, inverted: bool) -> str:
    """Return how many of `what` state the sentence.

    `inverted` marks a specificity, the share of messages that do not state it.
    """
    if estimate.share is None:
        return f"no verdict on the {what} was answered"
    share = 1 - estimate.share if inverted else estimate.share
    hits = round(share * estimate.count)
    return f"{hits} of {estimate.count} {what} ({_percent(share)}) state the sentence"


def _percent(share: float) -> str:
    return f"{share:.0%}"


def second_claim_request(
    prompt: Prompt, narrative: str, texts: Sequence[str]
) -> WriteRequest:
    """Return the request that names the claim of members not stating `narrative`."""
    user = f"First sentence: {narrative}\n\n{_tagged('message', texts)}"
    return WriteRequest(system=prompt.text, user=user, schema=_NARRATIVE_SCHEMA)


def length_retry_request(
    request: WriteRequest, narrative: str, *, words: int, settings: NamingConfig
) -> WriteRequest:
    """Return `request` again with the sentence it got and that sentence's length."""
    note = (
        f'Your previous sentence was: "{narrative}"\n'
        f"It has {words} words; the sentence must have {settings.min_words} to "
        f"{settings.max_words} words. Write it again within that length, stating "
        "one claim."
    )
    return _again(request, note)


def attribution_retry_request(
    request: WriteRequest, narrative: str, match: AttributionMatch
) -> WriteRequest:
    """Return `request` again with the sentence it got and the attribution it holds."""
    note = (
        f'Your previous sentence was: "{narrative}"\n'
        f'It contains "{match.wording}", which says who spreads the claim or frames '
        "it. Never say who spreads the claim or who is behind it, and add no framing "
        "such as propaganda or disinformation: state the claim itself. Write it "
        "again without that wording."
    )
    return _again(request, note)


def _again(request: WriteRequest, note: str) -> WriteRequest:
    return WriteRequest(
        system=request.system, user=f"{request.user}\n\n{note}", schema=request.schema
    )


def _tagged(tag: str, texts: Sequence[str]) -> str:
    return "\n".join(
        f'<{tag} n="{n}">\n{text}\n</{tag}>' for n, text in enumerate(texts, start=1)
    )


def capped(
    message_ids: Sequence[str], *, cap: int, rng: np.random.Generator
) -> list[str]:
    """Return `message_ids`, or a random `cap` of them in their order when more."""
    if len(message_ids) <= cap:
        return list(message_ids)
    chosen: list[int] = rng.choice(len(message_ids), size=cap, replace=False).tolist()
    return [message_ids[i] for i in sorted(chosen)]


def narrative_of(written: Written) -> str:
    """Return the sentence of a reply, stripped.

    Raises:
        WriteFailed: The reply has no non-empty string under `narrative`.
    """
    value = written.data.get("narrative")
    if not isinstance(value, str) or not value.strip():
        raise WriteFailed("the reply has no sentence under `narrative`")
    return value.strip()


def count_words(sentence: str) -> int:
    """Return the number of whitespace-separated tokens that hold a letter or digit.

    A hyphenated word counts once; a lone dash or other punctuation counts not at all.
    """
    return sum(any(c.isalnum() for c in token) for token in sentence.split())


def length_ok(words: int, *, settings: NamingConfig) -> bool:
    """Return whether `words` is within `min_words`..`max_words`."""
    return settings.min_words <= words <= settings.max_words


def parse_phrases(text: str) -> tuple[Phrase, ...]:
    """Return the phrases of a phrase list, one per line.

    A line is a case-insensitive substring, or after `re:` a case-insensitive regular
    expression; `#` starts a comment and blank lines are skipped.

    Raises:
        ValueError: A `re:` line is not a valid regular expression.
    """
    phrases = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("re:"):
            try:
                pattern = re.compile(line.removeprefix("re:").strip(), re.IGNORECASE)
            except re.error as err:
                raise ValueError(
                    f"line {number} is no regular expression: {err}"
                ) from err
        else:
            pattern = re.compile(re.escape(line), re.IGNORECASE)
        phrases.append(Phrase(line=line, pattern=pattern))
    return tuple(phrases)


def attribution(sentence: str, phrases: Sequence[Phrase]) -> AttributionMatch | None:
    """Return the first phrase that `sentence` matches, or None when none does.

    A phrase list cannot tell attribution from a sentence whose subject is the actor
    itself: "Pro-Kremlin channels lost half their audience" is flagged too. That is
    accepted for now; the judge of spec F30 is the half that can tell them apart.
    """
    for phrase in phrases:
        found = phrase.pattern.search(sentence)
        if found is not None:
            return AttributionMatch(phrase=phrase, wording=found.group(0))
    return None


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
type Retry = Literal["length", "attribution"]


@frozen
class TraceRecord:
    """One model call: what was shown, by message id only, and what came back.

    A write has `prompt_version` and its sentence in `narrative`; a reading has the
    sentence judged in `narrative` and the verdict in `answer` and `probabilities`.
    `status` is `answered`, `refused` or `failed`; `detail` holds the refusal
    category or failure reason. `candidate` counts the sentences written so far;
    `retry` says why a write asked again for its step's sentence, and is None for a
    first write and for a reading.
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
    retry: Retry | None = None

    @property
    def is_write(self) -> bool:
        return self.step in ("name", "revise", "second_claim")


@frozen
class SentenceCheck:
    """What the code checks of the sentences a cluster keeps.

    `words` counts the first sentence's words; `length_ok` and `attribution_pattern`
    cover the second sentence too, and the pattern is the first phrase line matched.
    """

    words: int
    length_ok: bool
    attribution_pattern: str | None


def check_sentences(
    sentences: Sequence[str], *, phrases: Sequence[Phrase], settings: NamingConfig
) -> SentenceCheck:
    """Return the length and attribution checks of `sentences`, the first one named."""
    matches = [attribution(sentence, phrases) for sentence in sentences]
    flagged = [match.phrase.line for match in matches if match is not None]
    return SentenceCheck(
        words=count_words(sentences[0]),
        length_ok=all(
            length_ok(count_words(sentence), settings=settings)
            for sentence in sentences
        ),
        attribution_pattern=flagged[0] if flagged else None,
    )


@frozen
class ClusterResult:
    """How one cluster was named.

    `coverage` is on the confirm set and None unless the cluster reached
    confirmation; `specificity` is the kept sentence's on the far set; `check` is
    None without a sentence.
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
    check: SentenceCheck | None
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

    The coverage and specificity medians are over the clusters that reached
    confirmation; `median_words` and the two check counts over those with a sentence.
    """

    clusters: Mapping[str, int]
    median_coverage: float | None
    median_specificity: float | None
    median_words: float | None
    length_failed: int
    attribution_flagged: int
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
    checks = [result.check for result in results if result.check is not None]
    records = [record for result in results for record in result.trace]
    writes = sum(record.is_write for record in records)
    return Summary(
        clusters={outcome: counted[outcome] for outcome in _OUTCOMES},
        median_coverage=_median(r.coverage for r in reached),
        median_specificity=_median(r.specificity for r in reached),
        median_words=_median_of([check.words for check in checks]),
        length_failed=sum(not check.length_ok for check in checks),
        attribution_flagged=sum(
            check.attribution_pattern is not None for check in checks
        ),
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
    return _median_of(
        [e.share for e in estimates if e is not None and e.share is not None]
    )


def _median_of(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None

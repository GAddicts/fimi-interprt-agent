"""Pure steps of naming: scopes, what the writer sees, its requests, and the summary."""

import hashlib
import re
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Self

import numpy as np
from attrs import frozen
from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from nuikit.config import Schema

from fimi_interprt_agent.pipeline.models.decisions.asking import Status
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    WriteRequest,
    Written,
)
from fimi_interprt_agent.pipeline.steps.sampling import passages
from fimi_interprt_agent.pipeline.steps.sampling.families import Family
from fimi_interprt_agent.pipeline.steps.support.steps import (
    STATUSES,
    Assignment,
    Candidate,
    Figures,
    Judgement,
    Unit,
)

type RoundStatus = Literal["proposed", "refused", "failed", "budget", "too_few"]
type Retry = Literal["length", "attribution"]

_CLAIMS_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {"narratives": {"type": "array", "items": {"type": "string"}}},
    "required": ["narratives"],
    "additionalProperties": False,
}
# A claim must be stated by at least two shown texts, so fewer cannot carry one.
_MIN_SHOWN = 2


class NamingConfig(Schema):
    """How candidate narratives are proposed for each cluster."""

    candidates_per_cluster: PositiveInt = Field(
        default=3,
        description="provisional; most claims one writer call returns, so a "
        "cluster can get this many per round",
    )
    sample_size: PositiveInt = Field(
        default=20, description="provisional; texts one writer call shows"
    )
    excerpt_chars: PositiveInt = Field(
        default=1500,
        description="provisional; a shown text is cut to its first this many "
        "characters at a paragraph or sentence end",
    )
    rounds: PositiveInt = Field(
        default=2,
        description="provisional; proposal rounds in total, the first one included",
    )
    min_uncovered: PositiveInt = Field(
        default=8,
        description="provisional; a cluster with fewer families that no candidate "
        "supports gets no further round",
    )
    max_calls_per_cluster: PositiveInt = Field(
        default=12, description="writer calls, retries included"
    )
    min_words: PositiveInt = 5
    max_words: PositiveInt = 15
    length_retries: NonNegativeInt = Field(
        default=2,
        description="per proposal; the last claims are kept even when still off "
        "length; claims that attribute get one more call after",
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
    """The proposing step's system prompt and the attribution phrases."""

    propose: Prompt
    attribution: tuple[Phrase, ...]


@frozen
class Placements:
    """What a placement run says of each cluster it placed.

    `topics` maps each cluster to keep to its topic; a cluster it lacks was
    dropped. `on_topic` holds the member messages whose own answer is a topic.
    """

    topics: Mapping[str, str]
    on_topic: frozenset[str]


@frozen
class ScopeCluster:
    """One cluster of a scope: the families read and the reading set in scope.

    `members` counts all its member messages, read or not.
    """

    cluster_id: str
    units: tuple[Unit, ...]
    reading: tuple[str, ...]
    members: int


@frozen
class Scope:
    """Clusters whose texts are assigned against the candidates of them all."""

    id: str
    clusters: tuple[ScopeCluster, ...]

    @property
    def units(self) -> tuple[Unit, ...]:
        return tuple(u for c in self.clusters for u in c.units)


def version_of(content: bytes) -> str:
    """Return the version of a prompt: the first 12 hex digits of its sha256."""
    return hashlib.sha256(content).hexdigest()[:12]


def scope_of(cluster_id: str, placements: Placements | None) -> str | None:
    """Return the scope of a cluster: its topic, or itself without placements.

    None: the placements dropped it.
    """
    if placements is None:
        return cluster_id
    return placements.topics.get(cluster_id)


def units_in_scope(
    cluster_id: str,
    families: Sequence[Family],
    *,
    placements: Placements | None,
    max_members: int,
    rng: np.random.Generator,
) -> tuple[Unit, ...]:
    """Return the families of a cluster to read, as units, sorted by representative.

    With placements only families whose representative is on a topic are read.
    When their members exceed `max_members`, whole families are drawn at random
    while they fit, the first one always.
    """
    kept = [
        f
        for f in families
        if placements is None or f.representative in placements.on_topic
    ]
    if sum(len(f.members) for f in kept) > max_members:
        drawn, total = [], 0
        for i in rng.permutation(len(kept)).tolist():
            size = len(kept[i].members)
            if drawn and total + size > max_members:
                continue
            drawn.append(kept[i])
            total += size
        kept = drawn
    units = [Unit(f.representative, f.members, cluster_id) for f in kept]
    return tuple(sorted(units, key=lambda u: u.representative_id))


def shown_texts(
    cluster: ScopeCluster,
    *,
    round_number: int,
    supported: frozenset[str],
    settings: NamingConfig,
    rng: np.random.Generator,
) -> list[str]:
    """Return the representatives a proposal shows, at most `sample_size`.

    Round 1 takes half from the reading set, in its order, and the rest at random
    from the cluster's units; later rounds draw at random from the units that no
    candidate is supported by (`supported` holds those that some candidate is).
    """
    reps = [u.representative_id for u in cluster.units]
    if round_number == 1:
        in_scope = set(reps)
        first = [r for r in cluster.reading if r in in_scope][
            : settings.sample_size // 2
        ]
        pool = [r for r in reps if r not in set(first)]
    else:
        first = []
        pool = [r for r in reps if r not in supported]
    count = min(settings.sample_size - len(first), len(pool))
    chosen: list[int] = rng.choice(len(pool), size=count, replace=False).tolist()
    return first + [pool[i] for i in chosen]


def uncovered(cluster: ScopeCluster, supported: frozenset[str]) -> int:
    """Return how many of a cluster's units no candidate is supported by."""
    return sum(u.representative_id not in supported for u in cluster.units)


def enough_shown(shown: Sequence[str]) -> bool:
    """Tell whether a proposal shows enough texts for a claim two of them state."""
    return len(shown) >= _MIN_SHOWN


def excerpt(text: str, *, settings: NamingConfig) -> str:
    """Return the start of `text` a proposal shows, cut at a paragraph or sentence."""
    return passages.first(text, passage_chars=settings.excerpt_chars)


def propose_request(
    prompt: Prompt, texts: Sequence[str], *, settings: NamingConfig
) -> WriteRequest:
    """Return the request that proposes up to `candidates_per_cluster` claims."""
    tagged = "\n".join(
        f'<text n="{n}">\n{text}\n</text>' for n, text in enumerate(texts, start=1)
    )
    ask = (
        f"Propose at most {settings.candidates_per_cluster} claims, each stated by "
        "at least two of the texts above."
    )
    return WriteRequest(
        system=prompt.text, user=f"{tagged}\n\n{ask}", schema=_CLAIMS_SCHEMA
    )


def claims_of(written: Written, *, settings: NamingConfig) -> list[str]:
    """Return the reply's claims, stripped, at most `candidates_per_cluster`.

    Raises:
        WriteFailed: The reply has no list of strings under `narratives`.
    """
    value = written.data.get("narratives")
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise WriteFailed("the reply has no list of sentences under `narratives`")
    claims = [v.strip() for v in value if v.strip()]
    return claims[: settings.candidates_per_cluster]


def length_retry_request(
    request: WriteRequest, claims: Sequence[str], *, settings: NamingConfig
) -> WriteRequest | None:
    """Return `request` again with the claims off length; None when none is."""
    off = [c for c in claims if not length_ok(count_words(c), settings=settings)]
    if not off:
        return None
    listed = "\n".join(f'- "{c}" has {count_words(c)} words' for c in off)
    note = (
        f"Your previous claims were off length:\n{listed}\n"
        f"Each sentence must have {settings.min_words} to {settings.max_words} "
        "words. Propose the claims again within that length."
    )
    return _again(request, note)


def attribution_retry_request(
    request: WriteRequest, claims: Sequence[str], phrases: Sequence[Phrase]
) -> WriteRequest | None:
    """Return `request` again with the attributions found; None when none is."""
    found = [(c, attribution(c, phrases)) for c in claims]
    flagged = [(c, m) for c, m in found if m is not None]
    if not flagged:
        return None
    listed = "\n".join(f'- "{c}" contains "{m.wording}"' for c, m in flagged)
    note = (
        f"Some of your previous claims say who spreads the claim or frame it:\n"
        f"{listed}\nNever say who spreads a claim or who is behind it, and add no "
        "framing such as propaganda or disinformation: state the claim itself. "
        "Propose the claims again without that wording."
    )
    return _again(request, note)


def _again(request: WriteRequest, note: str) -> WriteRequest:
    return WriteRequest(
        system=request.system, user=f"{request.user}\n\n{note}", schema=request.schema
    )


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


@frozen
class TraceRecord:
    """One writer call: what was shown, by message id only, and what came back.

    `status` is `answered`, `refused` or `failed`; `detail` holds the refusal
    category or failure reason; `retry` says why the call asked again, None for a
    first call.
    """

    scope: str
    cluster_id: str
    round: int
    prompt_version: str
    message_ids: tuple[str, ...]
    claims: tuple[str, ...]
    status: Status
    detail: str
    input_tokens: int
    output_tokens: int
    elapsed_s: float
    retry: Retry | None = None


@frozen
class Proposal:
    """One cluster's round: how it ended and the candidates it gave."""

    cluster_id: str
    round: int
    status: RoundStatus
    candidates: tuple[str, ...]


@frozen
class ScopeResult:
    """A named scope: candidates, their verdicts and judgements, and the calls made.

    `families` counts the units read; `assign_elapsed_s` is the time System 1
    took over the scope's assignments.
    """

    scope: Scope
    candidates: tuple[Candidate, ...]
    assignments: tuple[Assignment, ...]
    judgements: Mapping[str, Judgement]
    figures: Mapping[str, Figures]
    proposals: tuple[Proposal, ...]
    trace: tuple[TraceRecord, ...]
    assign_elapsed_s: float

    @property
    def covered(self) -> frozenset[str]:
        """Return the representatives some selected candidate is supported by."""
        selected = {c for c, j in self.judgements.items() if j.status == "selected"}
        return frozenset(
            a.representative_id
            for a in self.assignments
            if a.supports and a.narrative_id in selected
        )


@frozen
class ClusterFigures:
    """What one cluster's narratives cover; `scope` None for a dropped cluster."""

    cluster_id: str
    scope: str | None
    members: int
    families_read: int
    families_covered: int
    covered_share: float | None
    selected: int
    review: int


def cluster_figures(
    cluster_id: str, members: int, result: ScopeResult | None
) -> ClusterFigures:
    """Return the figures of one cluster, from its scope's result if it had one."""
    if result is None:
        return ClusterFigures(
            cluster_id, None, members, 0, 0, 0.0 if members else None, 0, 0
        )
    cluster = next(c for c in result.scope.clusters if c.cluster_id == cluster_id)
    covered = result.covered
    hit = [u for u in cluster.units if u.representative_id in covered]
    by_status = Counter(
        result.judgements[c.id].status
        for c in result.candidates
        if c.cluster_id == cluster_id
    )
    return ClusterFigures(
        cluster_id=cluster_id,
        scope=result.scope.id,
        members=members,
        families_read=len(cluster.units),
        families_covered=len(hit),
        covered_share=sum(len(u.members) for u in hit) / members if members else None,
        selected=by_status["selected"],
        review=by_status["review"],
    )


@frozen
class Summary:
    """A naming run's figures.

    `family_coverage` is the share of families read that some selected narrative
    is supported by; `message_coverage` the share of all member messages of the
    clusters named, dropped ones included, in those families. None when the
    denominator is 0. `decisions_per_s` is over the time System 1 assigned.
    """

    scopes: int
    clusters_read: int
    family_coverage: float | None
    message_coverage: float | None
    candidates_by_round: Mapping[str, int]
    candidates: Mapping[str, int]
    review_reasons: Mapping[str, int]
    rounds: Mapping[str, int]
    median_cluster_coverage: float | None
    writer_calls: int
    writer_input_tokens: int
    writer_output_tokens: int
    decisions: int
    decisions_unanswered: int
    decider_input_tokens: int
    decider_output_tokens: int
    assign_elapsed_s: float
    decisions_per_s: float | None
    elapsed_s: float


def summarise(
    results: Sequence[ScopeResult],
    clusters: Sequence[ClusterFigures],
    *,
    elapsed_s: float,
) -> Summary:
    """Return the run's figures over its scopes and clusters."""
    candidates = [c for r in results for c in r.candidates]
    judged = [r.judgements[c.id] for r in results for c in r.candidates]
    assignments = [a for r in results for a in r.assignments]
    trace = [t for r in results for t in r.trace]
    proposals = [p for r in results for p in r.proposals]
    families = sum(len(r.scope.units) for r in results)
    covered = sum(len(r.covered) for r in results)
    members = sum(c.members for c in clusters)
    covered_members = sum(
        len(u.members)
        for r in results
        for u in r.scope.units
        if u.representative_id in r.covered
    )
    assign_s = sum(r.assign_elapsed_s for r in results)
    decisions = sum(a.decisions for a in assignments)
    shares = [c.covered_share for c in clusters if c.scope is not None]
    statuses = Counter(j.status for j in judged)
    return Summary(
        scopes=len(results),
        clusters_read=sum(len(r.scope.clusters) for r in results),
        family_coverage=covered / families if families else None,
        message_coverage=covered_members / members if members else None,
        candidates_by_round={
            str(n): count
            for n, count in sorted(Counter(c.round for c in candidates).items())
        },
        candidates={status: statuses[status] for status in STATUSES},
        review_reasons=dict(
            sorted(Counter(j.reason for j in judged if j.reason).items())
        ),
        rounds=dict(sorted(Counter(p.status for p in proposals).items())),
        median_cluster_coverage=(
            statistics.median([s for s in shares if s is not None])
            if any(s is not None for s in shares)
            else None
        ),
        writer_calls=len(trace),
        writer_input_tokens=sum(t.input_tokens for t in trace),
        writer_output_tokens=sum(t.output_tokens for t in trace),
        decisions=decisions,
        decisions_unanswered=sum(a.status != "answered" for a in assignments),
        decider_input_tokens=sum(a.input_tokens for a in assignments),
        decider_output_tokens=sum(a.output_tokens for a in assignments),
        assign_elapsed_s=assign_s,
        decisions_per_s=decisions / assign_s if assign_s > 0 else None,
        elapsed_s=elapsed_s,
    )

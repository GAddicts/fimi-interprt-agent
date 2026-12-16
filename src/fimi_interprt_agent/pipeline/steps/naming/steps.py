"""Pure steps of naming: scopes, what the writer sees, its requests, and the summary."""

import hashlib
import json
import math
import re
import statistics
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
from attrs import field, frozen
from numpy.typing import NDArray
from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from nuikit.config import Schema
from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.models.decisions.asking import Status
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    WriteRequest,
    Written,
)
from fimi_interprt_agent.pipeline.steps.sampling import passages
from fimi_interprt_agent.pipeline.steps.sampling.families import Family
from fimi_interprt_agent.pipeline.steps.support.steps import (
    KINDS,
    KNOWN_KINDS,
    STATUSES,
    Assignment,
    Candidate,
    Confirmation,
    ConfirmSummary,
    Figures,
    Judgement,
    Kind,
    SupportConfig,
    Unit,
)

type RoundStatus = Literal["proposed", "refused", "failed", "budget", "too_few"]
type Retry = Literal["length", "attribution"]
type Stage = Literal["stage_a", "stage_b", "unclustered"]

_CLAIMS_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "narratives": {"type": "array", "items": {"type": "string"}},
        "events": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["narratives", "events"],
    "additionalProperties": False,
}
# A claim must be stated by at least two shown texts, so fewer cannot carry one.
_MIN_SHOWN = 2
# Fewest texts a stage B sample holds. A tenth of 200 texts stopped 29 of 36
# picks in a 30-cluster run; replayed on a full run, no floor kept 96.1% of the
# finds and stopped 48 picks with 3 or more, a floor of 100 kept 97.1% and
# stopped 37 for 48.3% of the pairs instead of 46.2%.
_MIN_SAMPLE_TEXTS = 100
# The sample-first rule's settings, which change nothing while it is off.
_SAMPLE_RULE = frozenset({"stage_b_sample_share", "stage_b_min_sample_support"})


class NamingConfig(Schema):
    """How candidate narratives are proposed for each cluster."""

    candidates_per_cluster: PositiveInt = Field(
        default=3,
        description="provisional; most interpretations or statements by named "
        "actors one writer call returns; event reports are counted apart",
    )
    events_per_cluster: NonNegativeInt = Field(
        default=2,
        description="provisional; most event reports one writer call returns "
        "besides them",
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
    resume_dir: Path | None = Field(
        default=None,
        description="run folder of an earlier name-clusters or interpret run; each "
        "topic (each cluster, without placements) it finished with the same texts, "
        "settings, prompts, models and seed is copied, not named again",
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
    `unclustered` maps a topic to the families of texts in no cluster whose own
    answer is that topic.
    """

    topics: Mapping[str, str]
    on_topic: frozenset[str]
    unclustered: Mapping[str, tuple[Unit, ...]] = field(factory=dict)


@frozen
class ScopeCluster:
    """One cluster of a scope: the families read and the reading set in scope.

    `members` counts all its member messages, read or not. `neighbours` are the
    other clusters of the scope whose texts its candidates are first compared
    with; None: all of them.
    """

    cluster_id: str
    units: tuple[Unit, ...]
    reading: tuple[str, ...]
    members: int
    neighbours: tuple[str, ...] | None = None


@frozen
class Scope:
    """Clusters whose texts are assigned against the candidates of them all.

    `unclustered` holds the families in no cluster that are compared with the
    scope's selected narratives at the end.
    """

    id: str
    clusters: tuple[ScopeCluster, ...]
    unclustered: tuple[Unit, ...] = ()

    @property
    def units(self) -> tuple[Unit, ...]:
        return tuple(u for c in self.clusters for u in c.units)

    def neighbourhood(self, cluster_id: str) -> tuple[Unit, ...]:
        """Return the units a candidate of `cluster_id` is first compared with."""
        cluster = next(c for c in self.clusters if c.cluster_id == cluster_id)
        if cluster.neighbours is None:
            return self.units
        kept = {cluster_id, *cluster.neighbours}
        return tuple(u for c in self.clusters if c.cluster_id in kept for u in c.units)


def nearest_clusters(
    centroids: Mapping[str, NDArray[np.floating]], k: int | None
) -> dict[str, tuple[str, ...] | None]:
    """Return, per cluster, the `k` others whose unit centroids are most similar.

    Ties go to the smaller id. None: no limit, every cluster with all the others.
    """
    ids = sorted(centroids)
    if k is None:
        return dict.fromkeys(ids)
    if not ids:
        return {}
    matrix = np.stack([np.asarray(centroids[i], dtype=np.float64) for i in ids])
    similarity = matrix @ matrix.T
    found: dict[str, tuple[str, ...] | None] = {}
    for row, cid in enumerate(ids):
        others = sorted(
            (j for j in range(len(ids)) if j != row),
            key=lambda j: (-similarity[row, j], ids[j]),
        )
        found[cid] = tuple(ids[j] for j in others[:k])
    return found


@frozen
class StageDecisions:
    """System 1 decisions by stage.

    `kinds` asks each candidate's kind, `stage_a` compares candidates with their
    neighbourhoods, `stage_b` the picked ones with the rest of their scope,
    `unclustered` the selected ones with the texts in no cluster.
    """

    kinds: int = 0
    stage_a: int = 0
    stage_b: int = 0
    unclustered: int = 0


@frozen
class Estimate:
    """The System 1 decisions a run may need, by stage.

    `stage_a` counts every candidate a cluster may propose against its
    neighbourhood's passages; `stage_b` and `unclustered` are upper bounds, from
    the most candidates the cover can pick, and their `_expected` figures assume
    the cover picks `expected_pick_share` of the candidates.
    """

    stage_a: int
    stage_b: int
    unclustered: int
    stage_b_expected: int = 0
    unclustered_expected: int = 0

    @property
    def total(self) -> int:
        return self.stage_a + self.stage_b + self.unclustered

    @property
    def expected(self) -> int:
        return self.stage_a + self.stage_b_expected + self.unclustered_expected


def estimate(
    scope: Scope,
    passage_counts: Mapping[str, int],
    *,
    naming: NamingConfig,
    support: SupportConfig,
) -> Estimate:
    """Return the decisions one scope may need; `passage_counts` maps each unit's.

    A cluster proposes at most `candidates_per_cluster` and `events_per_cluster`
    per round. The cover picks
    at most one candidate per `min_gain` families, and never more than there are
    candidates; each picked one is then compared with the passages outside the
    smallest neighbourhood and with those of the texts in no cluster. The
    expected figures take `expected_pick_share` of the candidates as picked, at
    most the bound, each compared with the passages outside the mean
    neighbourhood.
    """
    per_cluster = most_candidates(1, naming=naming)

    def count(units: Sequence[Unit]) -> int:
        return sum(passage_counts[u.representative_id] for u in units)

    whole = count(scope.units)
    near = [count(scope.neighbourhood(c.cluster_id)) for c in scope.clusters]
    candidates = per_cluster * len(scope.clusters)
    picks = candidates
    if support.min_gain > 0:
        picks = min(picks, int(len(scope.units) // support.min_gain))
    expected_picks = min(picks, candidates * support.expected_pick_share)
    outside = statistics.fmean([whole - n for n in near]) if near else 0.0
    return Estimate(
        stage_a=per_cluster * sum(near),
        stage_b=picks * (whole - min(near, default=whole)),
        unclustered=picks * count(scope.unclustered),
        stage_b_expected=math.ceil(expected_picks * outside),
        unclustered_expected=math.ceil(expected_picks * count(scope.unclustered)),
    )


def most_candidates(clusters: int, *, naming: NamingConfig) -> int:
    """Return the most candidates `clusters` clusters may propose over all rounds."""
    per_round = naming.candidates_per_cluster + naming.events_per_cluster
    return per_round * naming.rounds * clusters


def total(estimates: Sequence[Estimate]) -> Estimate:
    """Return the sum of several scopes' estimates."""
    return Estimate(
        stage_a=sum(e.stage_a for e in estimates),
        stage_b=sum(e.stage_b for e in estimates),
        unclustered=sum(e.unclustered for e in estimates),
        stage_b_expected=sum(e.stage_b_expected for e in estimates),
        unclustered_expected=sum(e.unclustered_expected for e in estimates),
    )


def check_estimate(found: Estimate, *, settings: SupportConfig) -> None:
    """Refuse a run whose stage A and expected later stages exceed `max_decisions`.

    Raises:
        ConfigError: Stage A plus the expected figures are above the limit.
    """
    if found.expected > settings.max_decisions:
        raise ConfigError(
            f"about {found.expected} System 1 decisions are expected (stage A "
            f"{found.stage_a}, counted for every candidate a cluster may propose; "
            f"stage B {found.stage_b_expected} expected, at most {found.stage_b}; "
            f"texts in no cluster {found.unclustered_expected} expected, at most "
            f"{found.unclustered}; expected with support.expected_pick_share "
            f"{settings.expected_pick_share}), above support.max_decisions "
            f"({settings.max_decisions}); raise support.max_decisions, lower "
            "support.scope_neighbours or read fewer texts or clusters"
        )


def count_sample(count: int, *, settings: SupportConfig) -> int:
    """Return how many of a picked candidate's `count` stage B texts are asked first.

    All of them when `stage_b_sample_share` is 1 or `count` is at most 100; else
    `ceil(stage_b_sample_share * count)`, at least 100.
    """
    if not settings.samples_first:
        return count
    share = math.ceil(settings.stage_b_sample_share * count)
    return min(count, max(share, _MIN_SAMPLE_TEXTS))


def split_sample(
    units: Sequence[Unit], *, settings: SupportConfig, rng: np.random.Generator
) -> tuple[list[Unit], list[Unit]]:
    """Return a picked candidate's stage B units asked first and those left after.

    The first are drawn without replacement, `count_sample` of them; both keep
    the order of `units`. Nothing is drawn from `rng` when all are asked at once,
    as with at most 100 units.
    """
    size = count_sample(len(units), settings=settings)
    if size >= len(units):
        return list(units), []
    drawn = set(rng.choice(len(units), size=size, replace=False).tolist())
    return (
        [u for i, u in enumerate(units) if i in drawn],
        [u for i, u in enumerate(units) if i not in drawn],
    )


def find_going_on(
    rest: Mapping[str, Sequence[Unit]],
    sample: Sequence[Assignment],
    *,
    settings: SupportConfig,
) -> list[str]:
    """Return the candidates of `rest` to compare with their rest, in its order.

    `rest` maps each picked candidate to its units left after the sample, and
    `sample` holds the sample's verdicts. A candidate goes on when its rest is
    not empty and at least `stage_b_min_sample_support` texts of its sample state
    it.
    """
    found = Counter(a.narrative_id for a in sample if a.supports)
    return [
        i
        for i, units in rest.items()
        if units and found[i] >= settings.stage_b_min_sample_support
    ]


def text_groups(
    lacking: Sequence[tuple[Candidate, Sequence[Unit]]],
) -> list[tuple[list[Candidate], list[Unit]]]:
    """Return the groups that ask each text about every candidate that lacks it.

    `lacking` pairs each candidate with the units it still has to be compared
    with, each list in scope order and free of repeats. Units lacked by the same
    candidates form one group, so `assign_groups` asks each passage about all of
    them in its calls. Groups come in the order of their first unit, candidates
    in the order of `lacking`, units in scope order; every (candidate, unit) pair
    is in exactly one group.
    """
    units: dict[str, Unit] = {}
    askers: dict[str, list[Candidate]] = {}
    for candidate, lacked in lacking:
        for unit in lacked:
            units.setdefault(unit.representative_id, unit)
            askers.setdefault(unit.representative_id, []).append(candidate)
    groups: dict[tuple[str, ...], tuple[list[Candidate], list[Unit]]] = {}
    for rep, candidates in askers.items():
        key = tuple(c.id for c in candidates)
        groups.setdefault(key, (candidates, []))[1].append(units[rep])
    return list(groups.values())


# Support settings that change what a run may spend or what confirmation asks,
# never what naming one scope finds.
_NOT_NAMING = frozenset(
    {
        "max_decisions",
        "expected_pick_share",
        "confirm",
        "confirm_concurrency",
        "max_confirm_calls",
        "confirm_statuses",
        "confirm_kinds",
        "min_confirmed_share",
    }
)


def fingerprint(
    scope: Scope,
    *,
    naming: NamingConfig,
    support: SupportConfig,
    prompts: Prompts,
    writer_model: str,
    decider_model: str,
    seed: int,
) -> dict[str, Any]:
    """Return what a scope's result depends on, by key, as JSON values.

    `writer_model` and `decider_model` are `model_name`s; `resume_dir` and the support
    settings in `_NOT_NAMING` are left out, so changing them keeps a checkpoint.
    So are the sample-first settings while `stage_b_sample_share` is 1, so a
    checkpoint written before they existed still matches.
    """
    left_out = set(_NOT_NAMING)
    if not support.samples_first:
        left_out |= _SAMPLE_RULE
    texts = {
        "clusters": [
            [
                c.cluster_id,
                [_unit(u) for u in c.units],
                list(c.reading),
                None if c.neighbours is None else list(c.neighbours),
            ]
            for c in scope.clusters
        ],
        "unclustered": [_unit(u) for u in scope.unclustered],
    }
    return {
        "scope": scope.id,
        "clusters": [[c.cluster_id, c.members, len(c.units)] for c in scope.clusters],
        "unclustered": len(scope.unclustered),
        "texts": _digest(texts),
        "naming": naming.model_dump(mode="json", exclude={"resume_dir"}),
        "support": support.model_dump(mode="json", exclude=left_out),
        "prompts": {
            "propose": prompts.propose.version,
            "attribution": _digest([p.line for p in prompts.attribution]),
        },
        "models": {"writer": writer_model, "decider": decider_model},
        "seed": seed,
    }


def _unit(unit: Unit) -> list[Any]:
    return [unit.representative_id, list(unit.members), unit.cluster_id]


def _digest(value: object) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def model_name(config: Mapping[str, Any]) -> str:
    """Return a model config's kind and model, with those of the deciders it nests.

    `config` is a writer or decider config as `model_dump` gives it; the
    address, keys and limits are left out, so a moved server keeps a checkpoint.
    """
    parts = [str(config.get("kind"))]
    if "model" in config:
        parts.append(str(config["model"]))
    parts += [
        f"({model_name(value)})"
        for value in config.values()
        if isinstance(value, Mapping) and "kind" in value
    ]
    return " ".join(parts)


def stale_keys(current: Mapping[str, Any], stored: Mapping[str, Any]) -> list[str]:
    """Return the keys of two fingerprints whose values differ, sorted."""
    return sorted(k for k in {*current, *stored} if current.get(k) != stored.get(k))


@frozen
class Resume:
    """Which scopes an earlier run finished alike, and the keys of those it did not.

    `stale` maps each scope whose checkpoint differs to the keys that differ.
    """

    resumed: frozenset[str] = frozenset()
    stale: Mapping[str, tuple[str, ...]] = field(factory=dict)


def plan_resume(
    current: Mapping[str, Mapping[str, Any]],
    stored: Mapping[str, Mapping[str, Any]],
) -> Resume:
    """Return the scopes to copy: those whose stored fingerprint equals the current.

    Both map a scope id to its fingerprint; a scope missing from `stored` has no
    complete checkpoint and is named again.
    """
    resumed, stale = set(), {}
    for scope_id, found in current.items():
        if scope_id not in stored:
            continue
        keys = stale_keys(found, stored[scope_id])
        if keys:
            stale[scope_id] = tuple(keys)
        else:
            resumed.add(scope_id)
    return Resume(frozenset(resumed), stale)


def checkpoint_name(scope_id: str) -> str:
    """Return the folder name of a scope's checkpoint.

    An id that is not a plain file name gets its unsafe characters replaced and
    a hash of the id appended, so two ids never share a folder.
    """
    # A leading dot would hide the folder and marks the temporary ones.
    safe = re.sub(r"[^A-Za-z0-9._-]|^\.", "_", scope_id)
    if safe == scope_id:
        return scope_id
    return f"{safe}-{hashlib.sha256(scope_id.encode('utf-8')).hexdigest()[:8]}"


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
    """Return the request for claims that interpret or report a statement, and events.

    It asks for up to `candidates_per_cluster` of the first under `narratives`
    and up to `events_per_cluster` event reports under `events`.
    """
    tagged = "\n".join(
        f'<text n="{n}">\n{text}\n</text>' for n, text in enumerate(texts, start=1)
    )
    ask = (
        f"Propose at most {settings.candidates_per_cluster} interpretations or "
        "statements by named actors under `narratives`, and at most "
        f"{settings.events_per_cluster} event reports under `events`, each stated "
        "by at least two of the texts above."
    )
    return WriteRequest(
        system=prompt.text, user=f"{tagged}\n\n{ask}", schema=_CLAIMS_SCHEMA
    )


def claims_of(written: Written, *, settings: NamingConfig) -> list[str]:
    """Return the reply's claims, stripped: its narratives, then its event reports.

    At most `candidates_per_cluster` narratives and `events_per_cluster` events;
    a reply without `events` has none.

    Raises:
        WriteFailed: The reply has no list of strings under `narratives`, or
            `events` is not one.
    """
    narratives, events = split_claims(written, settings=settings)
    return narratives + events


def split_claims(
    written: Written, *, settings: NamingConfig
) -> tuple[list[str], list[str]]:
    """Return the reply's narratives and its event reports apart, as `claims_of` does.

    Raises:
        WriteFailed: The reply has no list of strings under `narratives`, or
            `events` is not one.
    """
    narratives = _sentences(written.data.get("narratives"), "narratives")
    events = _sentences(written.data.get("events", []), "events")
    return (
        narratives[: settings.candidates_per_cluster],
        events[: settings.events_per_cluster],
    )


def _sentences(value: object, key: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise WriteFailed(f"the reply has no list of sentences under `{key}`")
    return [v.strip() for v in value if v.strip()]


@frozen
class KindAnswer:
    """System 1's kind for a candidate and its probability; None when it failed."""

    kind: Kind
    probability: float | None


def kind_of(probabilities: Mapping[str, float] | None) -> KindAnswer:
    """Return the kind with the largest probability; `unknown` without an answer."""
    if probabilities is None:
        return KindAnswer("unknown", None)
    kind = max(KNOWN_KINDS, key=lambda k: probabilities[k])
    return KindAnswer(kind, probabilities[kind])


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

    `assign_elapsed_s` is the time System 1 took over the scope's assignments;
    `decisions` counts its decisions by stage. `incomplete` holds the picked
    candidates whose comparison with the rest of the scope or with its texts in
    no cluster did not fit `max_decisions`. `sampled` holds the picked candidates
    compared with only a sample of the texts outside their neighbourhood, too
    few of which stated them (`stage_b_sample_share`).
    """

    scope: Scope
    candidates: tuple[Candidate, ...]
    assignments: tuple[Assignment, ...]
    judgements: Mapping[str, Judgement]
    figures: Mapping[str, Figures]
    proposals: tuple[Proposal, ...]
    trace: tuple[TraceRecord, ...]
    assign_elapsed_s: float
    decisions: StageDecisions = StageDecisions()
    kinds: Mapping[str, KindAnswer] = field(factory=dict)
    incomplete: frozenset[str] = frozenset()
    sampled: frozenset[str] = frozenset()

    @property
    def covered(self) -> frozenset[str]:
        """Return the representatives in a cluster some selected candidate covers."""
        return self.covered_by(None)

    def covered_by(self, kind: Kind | None) -> frozenset[str]:
        """Return the representatives in a cluster a selected one of `kind` covers.

        None: of any kind.
        """
        return self._covered(kind) & {u.representative_id for u in self.scope.units}

    @property
    def unclustered_covered(self) -> frozenset[str]:
        """Return the representatives in no cluster some selected candidate covers."""
        return self._covered(None) & {
            u.representative_id for u in self.scope.unclustered
        }

    def kind(self, candidate_id: str) -> Kind:
        """Return a candidate's kind; `unknown` when it was never asked."""
        answer = self.kinds.get(candidate_id)
        return "unknown" if answer is None else answer.kind

    def _covered(self, kind: Kind | None) -> frozenset[str]:
        selected = {
            c
            for c, j in self.judgements.items()
            if j.status == "selected" and (kind is None or self.kind(c) == kind)
        }
        return frozenset(
            a.representative_id
            for a in self.assignments
            if a.supports and a.narrative_id in selected
        )


@frozen
class ClusterFigures:
    """What one cluster's narratives cover; `scope` None for a dropped cluster.

    `families_covered` and `covered_share` count a text a selected narrative of
    any kind covers; `covered_share_<kind>` only those of that kind cover.
    """

    cluster_id: str
    scope: str | None
    members: int
    families_read: int
    families_covered: int
    covered_share: float | None
    covered_share_framing: float | None
    covered_share_statement: float | None
    covered_share_event: float | None
    covered_share_unknown: float | None
    selected: int
    review: int


def cluster_figures(
    cluster_id: str, members: int, result: ScopeResult | None
) -> ClusterFigures:
    """Return the figures of one cluster, from its scope's result if it had one."""
    none = 0.0 if members else None
    if result is None:
        return ClusterFigures(
            cluster_id, None, members, 0, 0, none, none, none, none, none, 0, 0
        )
    cluster = next(c for c in result.scope.clusters if c.cluster_id == cluster_id)

    def share(covered: frozenset[str]) -> float | None:
        hit = [u for u in cluster.units if u.representative_id in covered]
        return sum(len(u.members) for u in hit) / members if members else None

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
        covered_share=share(covered),
        covered_share_framing=share(result.covered_by("framing")),
        covered_share_statement=share(result.covered_by("statement")),
        covered_share_event=share(result.covered_by("event")),
        covered_share_unknown=share(result.covered_by("unknown")),
        selected=by_status["selected"],
        review=by_status["review"],
    )


@frozen
class KindCoverage:
    """Shares of families read and member messages one kind's selected cover."""

    family_coverage: float | None
    message_coverage: float | None


@frozen
class Summary:
    """A naming run's figures.

    `family_coverage` is the share of families read that some selected narrative
    is supported by; `message_coverage` the share of all member messages of the
    clusters named, dropped ones included, in those families. Both count texts in
    a cluster only; `unclustered_read` counts the families in no cluster read and
    `unclustered_coverage` the share of them a selected narrative covers. None
    when the denominator is 0. `coverage_by_kind` gives both shares for the
    selected narratives of each kind alone, `candidates_by_kind` the statuses of
    each kind. `incomplete` counts the selected narratives whose comparison
    with the rest of their topic did not fit `max_decisions`; `sampled` those
    compared with only a sample of it (`ScopeResult.sampled`).
    `decisions_by_stage` splits `decisions`;
    `decisions_per_s` is over the time System 1 assigned.
    """

    scopes: int
    clusters_read: int
    family_coverage: float | None
    message_coverage: float | None
    candidates_by_round: Mapping[str, int]
    candidates: Mapping[str, int]
    candidates_by_kind: Mapping[str, Mapping[str, int]]
    coverage_by_kind: Mapping[str, KindCoverage]
    review_reasons: Mapping[str, int]
    incomplete: int
    sampled: int
    rounds: Mapping[str, int]
    median_cluster_coverage: float | None
    unclustered_read: int
    unclustered_coverage: float | None
    writer_calls: int
    writer_input_tokens: int
    writer_output_tokens: int
    decisions: int
    decisions_by_stage: StageDecisions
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
    by_kind = Counter(
        (r.kind(c.id), r.judgements[c.id].status) for r in results for c in r.candidates
    )

    def coverage(kind: Kind) -> KindCoverage:
        reps = [(r, r.covered_by(kind)) for r in results]
        hit = sum(len(covered) for _, covered in reps)
        hit_members = sum(
            len(u.members)
            for r, covered in reps
            for u in r.scope.units
            if u.representative_id in covered
        )
        return KindCoverage(
            family_coverage=hit / families if families else None,
            message_coverage=hit_members / members if members else None,
        )

    unclustered = sum(len(r.scope.unclustered) for r in results)
    unclustered_covered = sum(len(r.unclustered_covered) for r in results)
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
        candidates_by_kind={
            kind: {status: by_kind[(kind, status)] for status in STATUSES}
            for kind in KINDS
        },
        coverage_by_kind={kind: coverage(kind) for kind in KINDS},
        review_reasons=dict(
            sorted(Counter(j.reason for j in judged if j.reason).items())
        ),
        incomplete=sum(
            r.judgements[c].status == "selected" for r in results for c in r.incomplete
        ),
        sampled=sum(
            r.judgements[c].status == "selected" for r in results for c in r.sampled
        ),
        rounds=dict(sorted(Counter(p.status for p in proposals).items())),
        median_cluster_coverage=(
            statistics.median([s for s in shares if s is not None])
            if any(s is not None for s in shares)
            else None
        ),
        unclustered_read=unclustered,
        unclustered_coverage=(
            unclustered_covered / unclustered if unclustered else None
        ),
        writer_calls=len(trace),
        writer_input_tokens=sum(t.input_tokens for t in trace),
        writer_output_tokens=sum(t.output_tokens for t in trace),
        decisions=decisions,
        decisions_by_stage=StageDecisions(
            kinds=sum(r.decisions.kinds for r in results),
            stage_a=sum(r.decisions.stage_a for r in results),
            stage_b=sum(r.decisions.stage_b for r in results),
            unclustered=sum(r.decisions.unclustered for r in results),
        ),
        decisions_unanswered=sum(a.status != "answered" for a in assignments),
        decider_input_tokens=sum(a.input_tokens for a in assignments),
        decider_output_tokens=sum(a.output_tokens for a in assignments),
        assign_elapsed_s=assign_s,
        decisions_per_s=decisions / assign_s if assign_s > 0 else None,
        elapsed_s=elapsed_s,
    )


@frozen
class ConfirmedCover:
    """Families and member messages a selected narrative's confirmed support covers."""

    families: int
    messages: int


def confirmed_cover(
    confirmations: Sequence[Confirmation],
    selected: Collection[str],
    *,
    members: Mapping[str, Sequence[str]],
    cluster_of: Mapping[str, str | None],
) -> dict[str | None, ConfirmedCover]:
    """Return, per cluster, what the confirmed support of `selected` covers.

    `members` maps each representative to its family's members, `cluster_of`
    each message to its cluster; a family's cluster is its representative's,
    None for a family in no cluster.
    """
    reps = {
        c.representative_id
        for c in confirmations
        if c.confirmed and c.narrative_id in selected
    }
    found: dict[str | None, list[str]] = {}
    for rep in sorted(reps):
        found.setdefault(cluster_of.get(rep), []).append(rep)
    return {
        cluster: ConfirmedCover(
            families=len(found_reps),
            messages=sum(len(members[r]) for r in found_reps),
        )
        for cluster, found_reps in found.items()
    }


@frozen
class ConfirmFigures:
    """What confirming a naming run found: System 2's calls and what they changed.

    `calls` holds the pairs' figures; `moved_to_review` counts the selected
    narratives that became `unconfirmed`; the coverage shares are over the
    families read and the member messages of the clusters, None when there are
    none; `unclustered_covered_confirmed` counts families in no cluster.
    """

    calls: ConfirmSummary
    narratives_asked: int
    moved_to_review: int
    family_coverage_confirmed: float | None
    message_coverage_confirmed: float | None
    unclustered_covered_confirmed: int


def confirm_line(figures: ConfirmFigures) -> str:
    """Return one line on a confirmation's outcome and cost."""

    def share(value: float | None) -> str:
        return "undefined" if value is None else f"{value:.0%}"

    calls = figures.calls
    by_kind = ", ".join(
        f"{kind} {share(value)}"
        for kind, value in calls.confirmed_share_by_kind.items()
    )
    return (
        f"System 2 confirmed {calls.confirmed} of {calls.pairs} pairs "
        f"({share(calls.confirmed_share)}; {by_kind}), {calls.refused} refused, "
        f"{calls.failed} failed; {figures.moved_to_review} narratives to review as "
        "unconfirmed; coverage on confirmed support "
        f"{share(figures.family_coverage_confirmed)} of families; "
        f"{calls.input_tokens} input and {calls.output_tokens} output tokens, "
        f"{calls.elapsed_s:.0f} s"
    )

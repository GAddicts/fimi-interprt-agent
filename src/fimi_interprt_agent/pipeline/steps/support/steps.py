"""Support of candidate narratives: verdicts, the greedy cover, statuses and figures."""

from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from typing import Literal

from attrs import frozen
from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveInt

from nuikit.config import Schema
from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.models.decisions.asking import Answer, Status
from fimi_interprt_agent.pipeline.steps.sampling import passages
from fimi_interprt_agent.pipeline.steps.sampling.passages import Passage

type Verdict = Literal["states", "disputes", "unrelated"]
type NarrativeStatus = Literal["selected", "review", "redundant", "unsupported"]
type Reason = Literal["low_support", "too_broad", "low_gain", "unconfirmed"]
type Kind = Literal["framing", "statement", "event", "unknown"]

KINDS: tuple[Kind, ...] = ("framing", "statement", "event", "unknown")
# The kinds System 1 can answer; `unknown` stands for no answer.
KNOWN_KINDS: tuple[Kind, ...] = KINDS[:-1]
# Kinds that explain a text rather than report it; they decide later proposal rounds.
EXPLAINING: frozenset[Kind] = frozenset({"framing", "statement"})

_VERDICTS: Mapping[str, Verdict] = {
    "states": "states",
    "disputes": "disputes",
    "unrelated": "unrelated",
}

STATUSES: tuple[NarrativeStatus, ...] = (
    "selected",
    "review",
    "redundant",
    "unsupported",
)


class ReadConfig(Schema):
    """How System 1 reads texts against narratives."""

    states_cutoff: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="provisional; a text supports a narrative from this probability "
        "of `states` on its best passage",
    )
    passage_chars: PositiveInt = Field(
        default=6000,
        description="longer texts are split at paragraph, then sentence ends, and "
        "each passage is asked",
    )
    narratives_per_request: PositiveInt = Field(
        default=20,
        description="System 1 questions asked in one call about one passage; 1: "
        "one call per narrative",
    )
    max_decisions: PositiveInt = Field(
        default=500_000,
        description="a run whose estimate of System 1 decisions is larger is "
        "refused before any System 1 call",
    )


class AssignConfig(ReadConfig):
    """How System 1 assigns texts to narratives and System 2 confirms its positives."""

    confirm: bool = Field(
        default=False,
        description="true: System 2 reads again each text System 1 says states a "
        "narrative, on the same passage, one text per duplicate family",
    )
    confirm_concurrency: PositiveInt = Field(
        default=8, description="System 2 calls at once"
    )
    max_confirm_calls: PositiveInt = Field(
        default=20_000,
        description="more pairs to confirm: the run stops before any System 2 "
        "call, the earlier tables written",
    )


class SupportConfig(AssignConfig):
    """How texts are assigned to candidate narratives and a covering set is chosen.

    Family counts are of duplicate families, one text standing for each.
    """

    max_members_read: PositiveInt = Field(
        default=2000,
        description="provisional; per cluster; more members in scope: whole "
        "families drawn at random up to this many members",
    )
    min_support_texts: PositiveInt = Field(
        default=3,
        description="provisional; fewer supporting families: never selected, and in "
        "review as low_support unless unsupported or redundant",
    )
    overlap_penalty: NonNegativeFloat = Field(
        default=0.5,
        description="provisional; a candidate's gain loses this much per "
        "supporting family already covered",
    )
    min_gain: NonNegativeFloat = Field(
        default=2,
        description="provisional; the cover stops when the best gain is below this",
    )
    redundant_share: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="provisional; a candidate not selected whose supporting "
        "families are covered by selected ones of its kind at least this much is "
        "redundant; 0.8 tripled the review queue on two stored runs and selected "
        "the same",
    )
    generic_share: float = Field(
        default=0.8,
        ge=0,
        le=1,
        description="provisional; a candidate supported by more than this share "
        "of its scope's families is kept for review as too_broad, never selected; "
        "at 0.5 a topic's central interpretation was set aside",
    )
    scope_neighbours: NonNegativeInt | None = Field(
        default=5,
        description="provisional; a candidate is first compared only with the texts "
        "of its own cluster and of this many clusters of its topic with the most "
        "similar centroids, and with the rest of the topic once the cover picks it; "
        "null: every candidate with the whole topic at once",
    )
    expected_pick_share: float = Field(
        default=0.25,
        ge=0,
        le=1,
        description="provisional; the decisions guard expects the cover to pick "
        "this share of the candidates; two measured runs selected 22% and 29%",
    )
    stage_b_sample_share: float = Field(
        default=1.0,
        gt=0,
        le=1,
        description="provisional; below 1, a picked candidate is first compared "
        "with this share of its topic's texts outside its neighbourhood, drawn at "
        "random but at least 100 of them, and with the rest only as "
        "stage_b_min_sample_support says; with at most 100 such texts, all at "
        "once; the max_decisions estimate still counts all of them",
    )
    stage_b_min_sample_support: PositiveInt = Field(
        default=2,
        description="provisional; fewer supporting families in its sample: a "
        "picked candidate is not compared with the rest, is marked sampled and "
        "keeps the support found so far",
    )
    confirm_statuses: list[NarrativeStatus] = Field(
        default=["selected"],
        description="used only with confirm",
    )
    confirm_kinds: list[Kind] = Field(
        default=list(KINDS),
        description="used only with confirm",
    )
    min_confirmed_share: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="provisional; a selected narrative System 2 read goes to "
        "review as unconfirmed when it confirms fewer than min_support_texts "
        "families, or a share of the families it answered about below this",
    )

    @property
    def samples_first(self) -> bool:
        """Tell whether stage B asks a sample of a candidate's texts first."""
        return self.stage_b_sample_share < 1


@frozen
class Unit:
    """One text standing for a family of duplicates; `cluster_id` None outside one."""

    representative_id: str
    members: tuple[str, ...]
    cluster_id: str | None = None


@frozen
class Candidate:
    """A candidate narrative: one sentence, where it came from and when.

    `cluster_id` is None for a narrative not proposed from a cluster; `round`
    counts from 1, 0 for one not proposed.
    """

    id: str
    sentence: str
    scope: str
    cluster_id: str | None = None
    round: int = 0


@frozen
class Assignment:
    """A text's verdict on one narrative, from its passage most likely to state it.

    `status` is `answered` when any passage was; `verdict`, the probabilities and
    `passage` are None otherwise. `decisions` counts the passages asked, `failed`
    those whose call failed.
    """

    narrative_id: str
    representative_id: str
    status: Status
    verdict: Verdict | None
    states: float | None
    disputes: float | None
    passage: Passage | None
    decisions: int
    input_tokens: int
    output_tokens: int
    failed: int = 0

    @property
    def supports(self) -> bool:
        return self.verdict == "states"


def estimate_decisions(narratives: int, passage_count: int) -> int:
    """Return the decisions of asking each of `passage_count` passages about each."""
    return narratives * passage_count


def passage_count(
    units: Sequence[Unit], texts: Mapping[str, str], *, settings: ReadConfig
) -> int:
    """Return the number of passages of the units' texts."""
    return sum(passage_counts(units, texts, settings=settings).values())


def passage_counts(
    units: Sequence[Unit], texts: Mapping[str, str], *, settings: ReadConfig
) -> dict[str, int]:
    """Return the number of passages of each unit's text, by representative."""
    return {
        u.representative_id: len(
            passages.split(
                texts[u.representative_id], passage_chars=settings.passage_chars
            )
        )
        for u in units
    }


def pair_groups(
    pairs: Sequence[tuple[str, str]], candidates: Sequence[Candidate]
) -> list[tuple[list[Candidate], list[Unit]]]:
    """Return one group per message: its listed candidates and itself as a unit.

    Messages in the order they first appear, candidates in the order of
    `candidates`; every narrative id of `pairs` must be one of theirs.
    """
    order = {c.id: i for i, c in enumerate(candidates)}
    listed: dict[str, set[str]] = {}
    for narrative_id, message_id in pairs:
        listed.setdefault(message_id, set()).add(narrative_id)
    return [
        (
            [candidates[order[n]] for n in sorted(ids, key=order.__getitem__)],
            [Unit(message_id, (message_id,))],
        )
        for message_id, ids in listed.items()
    ]


def check_decisions(estimate: int, *, settings: ReadConfig) -> None:
    """Refuse a run whose estimate of decisions exceeds `max_decisions`.

    Raises:
        ConfigError: The estimate is above the limit.
    """
    if estimate > settings.max_decisions:
        raise ConfigError(
            f"about {estimate} System 1 decisions are needed, above "
            f"support.max_decisions ({settings.max_decisions}); raise "
            "support.max_decisions or read fewer texts or clusters"
        )


def assignment_of(
    narrative_id: str,
    representative_id: str,
    answers: Sequence[tuple[Passage, Answer]],
    *,
    settings: ReadConfig,
) -> Assignment:
    """Return a text's verdict from the answers about each of its passages.

    The passage with the largest probability of `states` stands for the text,
    the first on ties. The text states the narrative when that probability is at
    least `states_cutoff`; else it disputes it when any passage's own answer is
    `disputes`; else it is unrelated.
    """
    answered = [(p, a.decision) for p, a in answers if a.decision is not None]
    tokens_in = sum(d.input_tokens for _, d in answered)
    tokens_out = sum(d.output_tokens for _, d in answered)
    failed = sum(a.status == "failed" for _, a in answers)
    if not answered:
        refused = any(a.status == "refused" for _, a in answers)
        status: Status = "refused" if refused else "failed"
        return Assignment(
            narrative_id=narrative_id,
            representative_id=representative_id,
            status=status,
            verdict=None,
            states=None,
            disputes=None,
            passage=None,
            decisions=len(answers),
            input_tokens=0,
            output_tokens=0,
            failed=failed,
        )
    passage, best = max(answered, key=lambda pair: pair[1].probabilities["states"])
    verdict: Verdict = "unrelated"
    if best.probabilities["states"] >= settings.states_cutoff:
        verdict = "states"
    elif any(d.answer == "disputes" for _, d in answered):
        verdict = "disputes"
    return Assignment(
        narrative_id=narrative_id,
        representative_id=representative_id,
        status="answered",
        verdict=verdict,
        states=best.probabilities["states"],
        disputes=best.probabilities["disputes"],
        passage=passage,
        decisions=len(answers),
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        failed=failed,
    )


def supporting(
    assignments: Sequence[Assignment],
) -> dict[str, frozenset[str]]:
    """Return, per narrative id, the representatives of the texts that state it."""
    found: dict[str, set[str]] = {}
    for a in assignments:
        found.setdefault(a.narrative_id, set())
        if a.supports:
            found[a.narrative_id].add(a.representative_id)
    return {narrative: frozenset(reps) for narrative, reps in found.items()}


def select(
    candidates: Sequence[str],
    support: Mapping[str, frozenset[str]],
    *,
    families: int,
    settings: SupportConfig,
    selectable: Collection[str] | None = None,
) -> list[str]:
    """Return the candidates a greedy cover picks, in pick order.

    Only candidates with at least `min_support_texts` and at most `generic_share`
    of the scope's `families` take part, and of those only the `selectable` ones;
    None: all. Each step picks the largest gain, the
    families it covers anew minus `overlap_penalty` times those already covered;
    ties go to the larger support, then to the earlier candidate. The cover stops
    when the best gain is below `min_gain`.
    """
    eligible = [
        c
        for c in candidates
        if _eligible(len(support.get(c, frozenset())), families, settings)
        and (selectable is None or c in selectable)
    ]
    covered: set[str] = set()
    picked: list[str] = []
    while eligible:
        best, best_key = None, None
        for position, candidate in enumerate(eligible):
            families_of = support[candidate]
            new = len(families_of - covered)
            gain = new - settings.overlap_penalty * (len(families_of) - new)
            key = (gain, len(families_of), -position)
            if best_key is None or key > best_key:
                best, best_key = candidate, key
        if best is None or best_key is None or best_key[0] < settings.min_gain:
            break
        picked.append(best)
        covered |= support[best]
        eligible.remove(best)
    return picked


def select_by_kind(
    candidates: Sequence[str],
    support: Mapping[str, frozenset[str]],
    *,
    kinds: Mapping[str, Kind],
    families: int,
    settings: SupportConfig,
) -> list[str]:
    """Return what the cover picks among the candidates of each kind apart.

    Kinds in the order of `KINDS`, each in pick order.
    """
    return [
        c
        for kind in KINDS
        for c in select(
            [c for c in candidates if kinds[c] == kind],
            support,
            families=families,
            settings=settings,
        )
    ]


def judge_by_kind(
    candidates: Sequence[str],
    support: Mapping[str, frozenset[str]],
    *,
    kinds: Mapping[str, Kind],
    families: int,
    settings: SupportConfig,
    selectable: Collection[str] | None = None,
) -> dict[str, Judgement]:
    """Return every candidate's judgement among the candidates of its own kind.

    The cover, `redundant`, `low_gain` and `too_broad` are each judged within one
    kind, `unknown` being one; see `judge`.
    """
    judged: dict[str, Judgement] = {}
    for kind in KINDS:
        judged |= judge(
            [c for c in candidates if kinds[c] == kind],
            support,
            families=families,
            settings=settings,
            selectable=selectable,
        )
    return {c: judged[c] for c in candidates}


def _eligible(support: int, families: int, settings: SupportConfig) -> bool:
    return support >= settings.min_support_texts and not _too_broad(
        support, families, settings
    )


def _too_broad(support: int, families: int, settings: SupportConfig) -> bool:
    return families > 0 and support > settings.generic_share * families


@frozen
class Judgement:
    """A candidate's status, the reason of a `review`, and what covers a redundant one.

    `covered_by` is the selected candidate that covers most of a redundant
    candidate's supporting families, the earlier picked on ties; None otherwise.
    """

    status: NarrativeStatus
    reason: Reason | None = None
    covered_by: str | None = None


def judge(
    candidates: Sequence[str],
    support: Mapping[str, frozenset[str]],
    *,
    families: int,
    settings: SupportConfig,
    selectable: Collection[str] | None = None,
) -> dict[str, Judgement]:
    """Return the judgement of every candidate of one scope of `families` families.

    Only `selectable` candidates can be selected; None: all.

    In order: no supporting family is `unsupported`; more than `generic_share`
    of the families is `review` as `too_broad`; picked by the cover is
    `selected`; at least `redundant_share` of its families covered by selected
    ones is `redundant`; fewer than `min_support_texts` families is `review` as
    `low_support`; the rest added too little to be picked, `review` as `low_gain`.
    """
    picked = select(
        candidates,
        support,
        families=families,
        settings=settings,
        selectable=selectable,
    )
    covered: set[str] = set().union(*(support[c] for c in picked))
    judged = {}
    for candidate in candidates:
        families_of = support.get(candidate, frozenset())
        if not families_of:
            judged[candidate] = Judgement("unsupported")
        elif _too_broad(len(families_of), families, settings):
            judged[candidate] = Judgement("review", "too_broad")
        elif candidate in picked:
            judged[candidate] = Judgement("selected")
        elif len(families_of & covered) >= settings.redundant_share * len(families_of):
            by = max(
                picked,
                key=lambda c: (len(families_of & support[c]), -picked.index(c)),
            )
            judged[candidate] = Judgement("redundant", covered_by=by)
        elif len(families_of) < settings.min_support_texts:
            judged[candidate] = Judgement("review", "low_support")
        else:
            judged[candidate] = Judgement("review", "low_gain")
    return judged


@frozen
class MessageInfo:
    """What the figures read of a message besides its text; None when unknown."""

    cluster_id: str | None
    source: str | None
    time: datetime | None


@frozen
class Figures:
    """A narrative's support in its scope.

    `families` and `messages` count the supporting texts in a cluster and in none,
    `unclustered` the supporting families in no cluster. `sources` is None when no
    source is known for any message, `earliest` when no time is; `share` is of the
    scope's families in a cluster, by those in a cluster, None for a scope without
    any.
    """

    families: int
    unclustered: int
    messages: int
    disputing: int
    clusters: int
    sources: int | None
    earliest: datetime | None
    share: float | None


def figures(
    assignments: Sequence[Assignment],
    units: Mapping[str, Unit],
    info: Mapping[str, MessageInfo],
    *,
    families: int,
    with_sources: bool,
) -> Figures:
    """Return the figures of one narrative from its assignments in its scope.

    `units` maps each representative to its family; `info` maps message ids to
    their metadata and may lack some; `with_sources` tells whether messages name
    a source at all.
    """
    supporting_units = [units[a.representative_id] for a in assignments if a.supports]
    members = [m for unit in supporting_units for m in unit.members]
    known = [info[m] for m in members if m in info]
    sources = {i.source for i in known if i.source is not None}
    times = [i.time for i in known if i.time is not None]
    clusters = {u.cluster_id for u in supporting_units if u.cluster_id is not None}
    clustered = sum(u.cluster_id is not None for u in supporting_units)
    return Figures(
        families=len(supporting_units),
        unclustered=len(supporting_units) - clustered,
        messages=len(members),
        disputing=sum(a.verdict == "disputes" for a in assignments),
        clusters=len(clusters),
        sources=len(sources) if with_sources else None,
        earliest=min(times) if times else None,
        share=clustered / families if families else None,
    )


@frozen
class MatchSummary:
    """What matching narratives against messages found and cost.

    `supporting` maps each narrative id to the messages that state it;
    `decisions_per_s` is None when no time passed.
    """

    narratives: int
    messages: int
    decisions: int
    decisions_unanswered: int
    input_tokens: int
    output_tokens: int
    supporting: Mapping[str, int]
    elapsed_s: float
    decisions_per_s: float | None


def summarise_match(
    assignments: Sequence[Assignment],
    *,
    narratives: Sequence[str],
    messages: int,
    elapsed_s: float,
) -> MatchSummary:
    """Return the figures of a match of `narratives` against `messages` messages."""
    decisions = sum(a.decisions for a in assignments)
    return MatchSummary(
        narratives=len(narratives),
        messages=messages,
        decisions=decisions,
        decisions_unanswered=sum(a.status != "answered" for a in assignments),
        input_tokens=sum(a.input_tokens for a in assignments),
        output_tokens=sum(a.output_tokens for a in assignments),
        supporting={
            n: sum(a.supports for a in assignments if a.narrative_id == n)
            for n in narratives
        },
        elapsed_s=elapsed_s,
        decisions_per_s=decisions / elapsed_s if elapsed_s > 0 else None,
    )


@frozen
class Pair:
    """A text System 1 says states a narrative, and the passage it said it on.

    The passage's offsets are in the representative's text.
    """

    narrative_id: str
    sentence: str
    representative_id: str
    passage: Passage


@frozen
class Confirmation:
    """System 2's verdict on a pair; `verdict` None when its call got no answer."""

    narrative_id: str
    representative_id: str
    status: Status
    verdict: Verdict | None
    input_tokens: int
    output_tokens: int

    @property
    def confirmed(self) -> bool | None:
        """Tell whether System 2 also says `states`; None without its verdict."""
        return None if self.verdict is None else self.verdict == "states"


def check_confirm_calls(pairs: int, *, settings: AssignConfig) -> None:
    """Refuse to confirm more pairs than `max_confirm_calls`, one call each.

    Raises:
        ConfigError: There are more pairs than the limit.
    """
    if pairs > settings.max_confirm_calls:
        raise ConfigError(
            f"{pairs} pairs of a narrative and a text that states it are to be "
            f"confirmed, above support.max_confirm_calls "
            f"({settings.max_confirm_calls}); the earlier tables are written; raise "
            "support.max_confirm_calls or narrow support.confirm_statuses or "
            "support.confirm_kinds"
        )


def confirmation_of(pair: Pair, answer: Answer) -> Confirmation:
    """Return System 2's verdict on a pair: its own answer to the question."""
    decision = answer.decision
    verdict = None if decision is None else _VERDICTS.get(decision.answer)
    return Confirmation(
        narrative_id=pair.narrative_id,
        representative_id=pair.representative_id,
        status=answer.status,
        verdict=verdict,
        input_tokens=0 if decision is None else decision.input_tokens,
        output_tokens=0 if decision is None else decision.output_tokens,
    )


@frozen
class Confirmed:
    """A narrative's support that System 2 confirmed.

    `families` and `messages` count the confirmed families and their members;
    `share` is of the families System 2 answered about, None when it answered
    about none.
    """

    families: int
    messages: int
    share: float | None


def confirmed_figures(
    confirmations: Sequence[Confirmation], members: Mapping[str, Sequence[str]]
) -> dict[str, Confirmed]:
    """Return, per narrative asked about, its confirmed support.

    `members` maps each representative to its family's members.
    """
    by_narrative: dict[str, list[Confirmation]] = {}
    for c in confirmations:
        by_narrative.setdefault(c.narrative_id, []).append(c)
    found = {}
    for narrative_id, found_for in by_narrative.items():
        confirmed = [c for c in found_for if c.confirmed]
        answered = sum(c.confirmed is not None for c in found_for)
        found[narrative_id] = Confirmed(
            families=len(confirmed),
            messages=sum(len(members[c.representative_id]) for c in confirmed),
            share=len(confirmed) / answered if answered else None,
        )
    return found


def is_unconfirmed(confirmed: Confirmed, *, settings: SupportConfig) -> bool:
    """Tell whether a selected narrative's confirmed support is too small to stand.

    It is when fewer than `min_support_texts` families are confirmed, or the
    confirmed share is below `min_confirmed_share`; such a narrative goes to
    `review` as `unconfirmed`.
    """
    low_share = confirmed.share is not None and (
        confirmed.share < settings.min_confirmed_share
    )
    return confirmed.families < settings.min_support_texts or low_share


@frozen
class ConfirmSummary:
    """What System 2 confirmed and cost, one call per pair.

    `confirmed_share` is of the pairs it answered about, None without any;
    `confirmed_share_by_kind` the same for the narratives of each kind asked
    about, empty when kinds are unknown. `refused` and `failed` pairs count as
    neither confirmed nor not.
    """

    pairs: int
    confirmed: int
    not_confirmed: int
    refused: int
    failed: int
    input_tokens: int
    output_tokens: int
    confirmed_share: float | None
    confirmed_share_by_kind: Mapping[str, float | None]
    elapsed_s: float


def summarise_confirm(
    confirmations: Sequence[Confirmation],
    *,
    kinds: Mapping[str, Kind] | None,
    elapsed_s: float,
) -> ConfirmSummary:
    """Return the figures of a confirmation; `kinds` maps narrative ids to kinds."""

    def share(found: Sequence[Confirmation]) -> float | None:
        answered = [c for c in found if c.confirmed is not None]
        if not answered:
            return None
        return sum(bool(c.confirmed) for c in answered) / len(answered)

    by_kind: dict[str, float | None] = {}
    if kinds is not None:
        for kind in KINDS:
            of_kind = [c for c in confirmations if kinds[c.narrative_id] == kind]
            if of_kind:
                by_kind[kind] = share(of_kind)
    return ConfirmSummary(
        pairs=len(confirmations),
        confirmed=sum(c.confirmed is True for c in confirmations),
        not_confirmed=sum(c.confirmed is False for c in confirmations),
        refused=sum(c.status == "refused" for c in confirmations),
        failed=sum(c.status == "failed" for c in confirmations),
        input_tokens=sum(c.input_tokens for c in confirmations),
        output_tokens=sum(c.output_tokens for c in confirmations),
        confirmed_share=share(confirmations),
        confirmed_share_by_kind=by_kind,
        elapsed_s=elapsed_s,
    )


def pairs_to_confirm(
    assignments: Sequence[Assignment], sentences: Mapping[str, str]
) -> list[Pair]:
    """Return the assignments that state as pairs to confirm, in order.

    `sentences` maps each narrative id to its sentence.
    """
    return [
        Pair(a.narrative_id, sentences[a.narrative_id], a.representative_id, a.passage)
        for a in assignments
        if a.supports and a.passage is not None
    ]


@frozen
class MatchConfirm:
    """What System 2 confirmed of a match; `supporting_confirmed` per narrative id."""

    calls: ConfirmSummary
    supporting_confirmed: Mapping[str, int]


def summarise_match_confirm(
    confirmations: Sequence[Confirmation],
    *,
    narratives: Sequence[str],
    elapsed_s: float,
) -> MatchConfirm:
    """Return the figures of confirming a match of `narratives`, each message alone."""
    confirmed = confirmed_figures(
        confirmations,
        {c.representative_id: (c.representative_id,) for c in confirmations},
    )
    return MatchConfirm(
        calls=summarise_confirm(confirmations, kinds=None, elapsed_s=elapsed_s),
        supporting_confirmed={
            n: confirmed[n].families if n in confirmed else 0 for n in narratives
        },
    )

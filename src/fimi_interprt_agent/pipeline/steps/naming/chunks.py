"""Pure steps of chunk naming: which clusters, what the writer sees, merging by meaning.

A chunk cluster is named when enough of its chunks come from messages placed on a
topic and from enough messages; the writer sees its most central chunks, one per
message first. Candidates of every cluster are then merged in rounds: each round
compares the groups' representatives with their nearest ones, joins those judged
the same claim and checks every member of a joining group against the
representative it joins, so each member was judged the same as its own group's
representative.
"""

from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import datetime
from typing import Literal

import numpy as np
from attrs import define, field, frozen
from numpy.typing import NDArray
from pydantic import Field, PositiveInt

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.index.search import ChunkIndex, MessageIndex
from fimi_interprt_agent.pipeline.models.writers.base import Written
from fimi_interprt_agent.pipeline.steps.naming import steps
from fimi_interprt_agent.pipeline.steps.naming.steps import KindAnswer, NamingConfig
from fimi_interprt_agent.pipeline.steps.sampling import passages
from fimi_interprt_agent.pipeline.steps.sampling.passages import Passage
from fimi_interprt_agent.pipeline.steps.support import counting
from fimi_interprt_agent.pipeline.steps.support.counting import (
    CountConfig,
    CountedChunk,
    Shortlist,
    Totals,
)
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Assignment,
    Confirmation,
    Judgement,
    MessageInfo,
    SupportConfig,
    Verdict,
)

type ClaimList = Literal["narratives", "events"]
type PairKind = Literal["shortlist", "member"]
# System 1's probability that each sentence, read as a text, states the other.
type Both = tuple[float, float]
type Judge = Callable[[Sequence[tuple[str, str]]], Sequence[Both | None]]
# Characters of a chunk's piece looked up alone when the chunk is no verbatim slice.
_ANCHOR_CHARS = 40


class ChunkNamingConfig(CountConfig):
    """Whether interpret names chunk clusters, and how it merges and counts them.

    The writer's request and what it shows follow `naming`; the decisions guard,
    the confirmation limit and the status rule follow `support`.
    """

    enabled: bool = Field(
        default=False,
        description="true: interpret places the messages, names the manifest's "
        "chunk clusters, merges their candidates by meaning, counts the chunks "
        "that state each narrative and has System 2 confirm them whatever "
        "support.confirm says",
    )
    min_on_topic_share: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="provisional; a chunk cluster is named only when at least this "
        "share of its chunks come from messages placed on a topic",
    )
    min_parents: PositiveInt = Field(
        default=2,
        description="provisional; a chunk cluster is named only when its chunks "
        "come from at least this many messages",
    )
    merge_neighbours: PositiveInt = Field(
        default=10,
        description="provisional; at most this many nearest candidates of its own "
        "list, narratives or events, compared with each one in a merge round",
    )
    merge_similarity: float = Field(
        default=0.6,
        ge=-1,
        le=1,
        description="provisional; less cosine similarity: two groups' "
        "representatives are not compared",
    )
    merge_sure: float = Field(
        default=0.93,
        ge=-1,
        le=1,
        description="provisional; this cosine similarity or more: the same claim "
        "without asking System 1",
    )
    merge_threshold: float = Field(
        default=0.65,
        ge=0,
        le=1,
        description="provisional; two candidates make the same claim when System 1 "
        "gives each, read as a text, at least this probability of stating the other",
    )
    merge_rounds: PositiveInt = Field(
        default=3,
        description="at most; merging also stops after a round that merges nothing",
    )
    writer_concurrency: PositiveInt = Field(
        default=8, description="writer calls at once while naming chunk clusters"
    )


@frozen
class ChunkCluster:
    """One chunk cluster: its size, how many messages it comes from, its topic.

    `on_topic_share` is the share of its chunks whose message is on a topic, and
    `topic` the most frequent of those topics, None when there is none; `named`
    tells whether it passes the naming rules.
    """

    cluster_id: str
    chunks: int
    parents: int
    on_topic_share: float
    topic: str | None
    named: bool


def describe(
    cluster_id: str,
    chunk_ids: Sequence[str],
    *,
    parents: Mapping[str, str],
    topics: Mapping[str, str | None],
    settings: ChunkNamingConfig,
) -> ChunkCluster:
    """Return a chunk cluster's figures and whether it is named.

    `parents` maps each chunk to its message and `topics` each message to its
    topic, None or missing when it is on none. Ties between topics go to the
    smaller name. A cluster is named with at least `min_on_topic_share` of its
    chunks on a topic, a topic, and `min_parents` messages.
    """
    counts = Counter(topics.get(parents[c]) for c in chunk_ids)
    on_topic = sum(n for t, n in counts.items() if t is not None)
    named_topics = sorted(t for t in counts if t is not None)
    topic = max(named_topics, key=lambda t: counts[t], default=None)
    share = on_topic / len(chunk_ids) if chunk_ids else 0.0
    parent_count = len({parents[c] for c in chunk_ids})
    return ChunkCluster(
        cluster_id=cluster_id,
        chunks=len(chunk_ids),
        parents=parent_count,
        on_topic_share=share,
        topic=topic,
        named=topic is not None
        and share >= settings.min_on_topic_share
        and parent_count >= settings.min_parents,
    )


def order_by_centrality(index: MessageIndex, cluster_id: str) -> list[str]:
    """Return a cluster's chunks, the most similar to its centroid first, ties by id."""
    ids = search.members(index, cluster_id)
    centre = search.centroid(index, cluster_id)
    score = {c: float(search.vector(index, c) @ centre) for c in ids}
    return sorted(ids, key=lambda c: (-score[c], c))


def pick_shown(
    order: Sequence[str], parents: Mapping[str, str], *, settings: NamingConfig
) -> list[str]:
    """Return the chunks a proposal shows: one per message first, in `order`.

    At most `sample_size`; once every message has one, the rest in `order`.
    """
    first, rest, seen = [], [], set()
    for chunk in order:
        (rest if parents[chunk] in seen else first).append(chunk)
        seen.add(parents[chunk])
    return (first + rest)[: settings.sample_size]


def format_shown(text: str, title: str, *, settings: NamingConfig) -> str:
    """Return a shown chunk's excerpt under its message's title, if it has one."""
    excerpt = steps.excerpt(text, settings=settings)
    return f"[Title: {title}]\n{excerpt}" if title.strip() else excerpt


@frozen
class ChunkCandidate:
    """A sentence the writer proposed for a chunk cluster, and the list it came in."""

    id: str
    cluster_id: str
    topic: str
    list: ClaimList
    sentence: str


def parse_candidates(
    cluster: ChunkCluster, written: Written, *, settings: NamingConfig
) -> list[ChunkCandidate]:
    """Return a reply's claims as candidates, its narratives first, then events.

    Ids are the cluster's id with `-n1`, `-n2` for narratives and `-e1` for
    events.

    Raises:
        WriteFailed: The reply is off the schema, as `steps.split_claims` says.
    """
    narratives, events = steps.split_claims(written, settings=settings)
    topic = cluster.topic or ""
    found: list[tuple[str, ClaimList, list[str]]] = [
        ("n", "narratives", narratives),
        ("e", "events", events),
    ]
    return [
        ChunkCandidate(
            f"{cluster.cluster_id}-{tag}{n}", cluster.cluster_id, topic, name, s
        )
        for tag, name, sentences in found
        for n, s in enumerate(sentences, start=1)
    ]


def shortlist_pairs(
    ids: Sequence[str],
    vectors: NDArray[np.floating],
    lists: Sequence[ClaimList],
    *,
    settings: ChunkNamingConfig,
) -> list[tuple[str, str, float]]:
    """Return the pairs to judge: each item with its nearest ones of its own list.

    `vectors` are unit rows in the order of `ids`. Each item takes its
    `merge_neighbours` most similar items of the same list with at least
    `merge_similarity`. Each pair once, its smaller id first, sorted.
    """
    found: dict[tuple[str, str], float] = {}
    for name in sorted(set(lists)):
        rows = [i for i, v in enumerate(lists) if v == name]
        if len(rows) < 2:
            continue
        block = np.asarray(vectors, dtype=np.float64)[rows]
        sims = block @ block.T
        np.fill_diagonal(sims, -np.inf)
        k = min(settings.merge_neighbours, len(rows) - 1)
        for i, row in enumerate(sims):
            for j in np.argpartition(-row, k - 1)[:k].tolist():
                if row[j] < settings.merge_similarity:
                    continue
                a, b = sorted((ids[rows[i]], ids[rows[int(j)]]))
                found[(a, b)] = float(row[j])
    return [(a, b, s) for (a, b), s in sorted(found.items())]


def group_by_leader(
    items: Sequence[str],
    same: Mapping[str, Collection[str]],
    parents: Mapping[str, Collection[str]],
) -> dict[str, str]:
    """Return each item's leader: itself, or a leader it was judged the same as.

    Items go in order of most `parents`, then id. An item joins the leader it
    was judged the same as whose group holds the most parents so far, the
    earlier on ties; with none it leads a group of its own.
    """
    order = sorted(items, key=lambda i: (-len(parents[i]), i))
    position = {item: n for n, item in enumerate(order)}
    leader_of: dict[str, str] = {}
    grown: dict[str, set[str]] = {}
    for item in order:
        leaders = [j for j in same.get(item, ()) if leader_of.get(j) == j]
        if leaders:
            lead = max(leaders, key=lambda j: (len(grown[j]), -position[j]))
            leader_of[item] = lead
            grown[lead] |= set(parents[item])
        else:
            leader_of[item] = item
            grown[item] = set(parents[item])
    return leader_of


@frozen
class MergePair:
    """One pair judged while merging, in a round, and System 1's answers.

    `kind` is `shortlist` for representatives compared as nearest neighbours,
    `member` for a member checked against a representative. Without `asked` the
    pair was the same by similarity alone and the probabilities are None; they
    are None too when a call failed, and the pair is then not the same.
    """

    a: str
    b: str
    round: int
    kind: PairKind
    similarity: float
    states_ab: float | None
    states_ba: float | None
    asked: bool
    same: bool


@frozen
class Merged:
    """The groups merging left, by representative, and how it got there.

    `groups` maps each representative to its members, itself first.
    `merged_in` gives the last round a group gained members in, 0 for none;
    `rounds` counts the rounds run.
    """

    groups: Mapping[str, tuple[str, ...]]
    merged_in: Mapping[str, int]
    rounds: int
    pairs: tuple[MergePair, ...]


def merge(
    ids: Sequence[str],
    *,
    vectors: NDArray[np.floating],
    lists: Sequence[ClaimList],
    parents: Mapping[str, Collection[str]],
    judge: Judge,
    settings: ChunkNamingConfig,
) -> Merged:
    """Return the groups of candidates that make the same claim.

    `vectors` are the candidates' unit rows in the order of `ids`, `lists` the
    list each came in and `parents` the messages of each one's cluster. A pair
    is the same with at least `merge_sure` similarity, else when `judge` gives
    both probabilities at least `merge_threshold`. Round 1 starts from each
    candidate alone. Each round shortlists the representatives' nearest pairs
    (`shortlist_pairs`), judges those not judged in an earlier round, whose answer
    stands, and has `group_by_leader` say which group joins which; every other
    member of a joining group is then judged against the representative it
    joins, and only those judged the same move. The members left stay a group
    under the one with the most parents, and are judged against it in turn until
    each stands with its own representative.
    Merging stops after a round that joins nothing, or after `merge_rounds`.
    """
    run = _Merging(
        row={c: i for i, c in enumerate(ids)},
        unit=np.asarray(vectors, dtype=np.float64),
        lists=dict(zip(ids, lists, strict=True)),
        parents=parents,
        judge=judge,
        settings=settings,
    )
    run.members = {c: [c] for c in ids}
    run.merged_in = dict.fromkeys(ids, 0)
    rounds = 0
    for round_number in range(1, settings.merge_rounds + 1):
        rounds = round_number
        if not run.round(round_number):
            break
    return Merged(
        groups={rep: tuple(group) for rep, group in sorted(run.members.items())},
        merged_in={rep: run.merged_in[rep] for rep in sorted(run.members)},
        rounds=rounds,
        pairs=tuple(run.pairs),
    )


@define
class _Merging:
    """The state of one merge: the groups, the pairs judged and their answers."""

    row: Mapping[str, int]
    unit: NDArray[np.float64]
    lists: Mapping[str, ClaimList]
    parents: Mapping[str, Collection[str]]
    judge: Judge
    settings: ChunkNamingConfig
    members: dict[str, list[str]] = field(factory=dict)
    merged_in: dict[str, int] = field(factory=dict)
    known: dict[frozenset[str], bool] = field(factory=dict)
    pairs: list[MergePair] = field(factory=list)

    def round(self, round_number: int) -> bool:
        """Run one round; tell whether any group joined another."""
        reps = sorted(self.members)
        found = shortlist_pairs(
            reps,
            self.unit[[self.row[c] for c in reps]],
            [self.lists[c] for c in reps],
            settings=self.settings,
        )
        self.ask([(a, b) for a, b, _ in found], round_number, "shortlist")
        same: dict[str, set[str]] = {}
        for a, b, _ in found:
            if self.same(a, b):
                same.setdefault(a, set()).add(b)
                same.setdefault(b, set()).add(a)
        weights = {
            rep: {p for m in self.members[rep] for p in self.parents[m]} for rep in reps
        }
        leader_of = group_by_leader(reps, same, weights)
        joiners = [b for b in reps if leader_of[b] != b]
        self.ask(
            [(m, leader_of[b]) for b in joiners for m in self.members[b][1:]],
            round_number,
            "member",
        )
        staying: list[tuple[list[str], int]] = []
        for b in joiners:
            lead, group = leader_of[b], self.members.pop(b)
            earlier = self.merged_in.pop(b)
            self.members[lead] += [b, *(m for m in group[1:] if self.same(m, lead))]
            self.merged_in[lead] = round_number
            left = [m for m in group[1:] if not self.same(m, lead)]
            if left:
                staying.append((left, earlier))
        self.regroup(staying, round_number)
        return bool(joiners)

    def regroup(self, pending: list[tuple[list[str], int]], round_number: int) -> None:
        """Give the members left by a joining group representatives of their own.

        Each set left takes its member with the most parents, the earlier on
        ties, as representative; those judged different from it start the next
        set. `pending` pairs each set with its group's last merge round.
        """
        while pending:
            leads = []
            for group, earlier in pending:
                lead = max(group, key=lambda m: (len(self.parents[m]), -self.row[m]))
                leads.append((lead, [m for m in group if m != lead], earlier))
            self.ask(
                [(m, lead) for lead, rest, _ in leads for m in rest],
                round_number,
                "member",
            )
            pending = []
            for lead, rest, earlier in leads:
                kept = [m for m in rest if self.same(m, lead)]
                self.members[lead] = [lead, *kept]
                self.merged_in[lead] = earlier if kept else 0
                left = [m for m in rest if not self.same(m, lead)]
                if left:
                    pending.append((left, earlier))

    def same(self, a: str, b: str) -> bool:
        return self.known[frozenset((a, b))]

    def ask(
        self, wanted: Sequence[tuple[str, str]], round_number: int, kind: PairKind
    ) -> None:
        """Judge the pairs of `wanted` not judged yet, and record them."""
        new = list(
            dict.fromkeys(
                (min(a, b), max(a, b))
                for a, b in wanted
                if frozenset((a, b)) not in self.known
            )
        )
        similarity = {
            (a, b): float(self.unit[self.row[a]] @ self.unit[self.row[b]])
            for a, b in new
        }
        to_ask = [p for p in new if similarity[p] < self.settings.merge_sure]
        answers = dict(zip(to_ask, self.judge(to_ask), strict=True)) if to_ask else {}
        for a, b in new:
            asked = (a, b) in answers
            both = answers.get((a, b))
            same = not asked or (
                both is not None and min(both) >= self.settings.merge_threshold
            )
            self.known[frozenset((a, b))] = same
            self.pairs.append(
                MergePair(
                    a=a,
                    b=b,
                    round=round_number,
                    kind=kind,
                    similarity=similarity[(a, b)],
                    states_ab=None if both is None else both[0],
                    states_ba=None if both is None else both[1],
                    asked=asked,
                    same=same,
                )
            )


def locate(chunk: str, parent: str, *, passage_chars: int) -> Passage | None:
    """Return where a chunk's text lies in its message's text; None when it does not.

    The chunk is stripped first; an empty one lies nowhere. A chunker may clean
    the text it cuts, dropping hashtags, emoji or mentions, so a chunk that is no
    verbatim slice is placed by its pieces of `_ANCHOR_CHARS` characters: from
    where the first piece found in the parent starts, less the characters before
    it, to where the last one found ends, plus the characters after it. A span
    more than twice the chunk's length is no match. The span keeps at most
    `passage_chars` characters from its start.
    """
    needle = chunk.strip()
    if not needle:
        return None
    start = parent.find(needle)
    if start >= 0:
        return Passage(start, start + min(len(needle), passage_chars))
    size = min(_ANCHOR_CHARS, len(needle))
    offsets = sorted({*range(0, len(needle) - size + 1, size), len(needle) - size})
    hits = [(o, parent.find(needle[o : o + size])) for o in offsets]
    found = [(o, at) for o, at in hits if at >= 0]
    if not found:
        return None
    (first_o, first_at), (last_o, last_at) = found[0], found[-1]
    start = max(first_at - first_o, 0)
    end = min(last_at + len(needle) - last_o, len(parent))
    if end <= start or end - start > 2 * len(needle):
        end = min(first_at + len(needle) - first_o, len(parent))
    return Passage(start, min(end, start + passage_chars))


@frozen
class ChunkRead:
    """One chunk System 1 read about a narrative, and what both systems said.

    `rank` is the chunk's rank among its narrative's pool, None for an own
    cluster's chunk outside it; `sampled` marks a chunk of the tail sample.
    `verdict` and `states` are System 1's on the chunk's duplicate family, None
    when its call got no answer; `asked` tells whether System 2 was asked about
    the family, and `confirmed` is its answer, None when it was not asked or got
    no answer.
    """

    narrative_id: str
    chunk_id: str
    parent_id: str
    rank: int | None
    sampled: bool
    verdict: Verdict | None
    states: float | None
    asked: bool
    confirmed: bool | None


@frozen
class ChunkNarrative:
    """A merged narrative: its representative candidate, its group and its counts.

    `id`, `sentence`, `list`, `scope` and `cluster_id` are the representative's;
    `cluster_ids` and `topics` those of every member. `read_depth` counts the
    ranks of its pool System 1 read before it stopped. `totals` counts its
    confirmed chunks and parent messages; `unclustered`, `clusters`, `sources`
    and `earliest` describe those messages as message figures do, each message
    its own family; `disputing` counts the exact chunks System 1 says dispute
    it.
    """

    id: str
    sentence: str
    list: ClaimList
    scope: str
    cluster_id: str
    cluster_ids: tuple[str, ...]
    topics: tuple[str, ...]
    candidates: int
    merge_round: int
    read_depth: int
    kind: KindAnswer
    judgement: Judgement
    totals: Totals
    unclustered: int
    disputing: int
    clusters: int
    sources: int | None
    earliest: datetime | None


@frozen
class ChunkInputs:
    """What chunk naming reads: the chunks, the texts, and the messages' figures.

    `texts` and `titles` are the messages', `chunk_texts` the chunks'; `topics`
    maps each message to its own topic, None when it is on none; `with_sources`
    tells whether messages name a source at all.
    """

    chunks: ChunkIndex
    chunk_texts: Mapping[str, str]
    texts: Mapping[str, str]
    titles: Mapping[str, str]
    info: Mapping[str, MessageInfo]
    topics: Mapping[str, str | None]
    with_sources: bool


@frozen
class Counted:
    """What both systems said of each narrative's chunks, and what was read.

    `verdicts`, `asked` and `confirmed` are keyed by (narrative, chunk): System
    1's verdict, whether System 2 was asked, and its answer; `shortlists` and
    `samples` by narrative, a sample as (row, rank) pairs. `at_most` is the bound
    the guard checked, `decisions` the System 1 decisions made, `elapsed_s` the
    confirmation's time.
    """

    verdicts: Mapping[tuple[str, str], Assignment]
    asked: Mapping[tuple[str, str], bool]
    confirmed: Mapping[tuple[str, str], bool | None]
    shortlists: Mapping[str, Shortlist]
    samples: Mapping[str, Sequence[tuple[int, int]]]
    confirmations: tuple[Confirmation, ...]
    at_most: int
    decisions: int
    elapsed_s: float = 0.0


def read_chunks(
    shortlists: Mapping[str, Shortlist],
    samples: Mapping[str, Sequence[tuple[int, int]]],
    ids: Sequence[str],
) -> list[tuple[str, str]]:
    """Return every (narrative, chunk id) pair System 1 read, exact then sampled.

    `ids` are the chunk index's ids by row.
    """
    found = [(rep, ids[row]) for rep, s in shortlists.items() for row in s.exact]
    found += [(rep, ids[row]) for rep, drawn in samples.items() for row, _ in drawn]
    return found


def best_chunks(exact: Sequence[ChunkRead]) -> dict[str, ChunkRead]:
    """Return, per confirmed parent, its chunk System 1 is surest states, ties by id."""
    best: dict[str, ChunkRead] = {}
    for r in sorted(exact, key=lambda r: (-(r.states or 0.0), r.chunk_id)):
        if r.confirmed and r.parent_id not in best:
            best[r.parent_id] = r
    return best


@frozen
class Assembled:
    """The narratives, every chunk read, and the parents that support each.

    `assignments` and `confirmations` hold one row per narrative and confirmed
    parent, on the passage of its best chunk, as a naming run's confirmed
    support; `in_cluster` tells of each such parent whether its message is in a
    cluster. `not_located` counts the parents whose best chunk was not found in
    their text, so their first passage stands.
    """

    narratives: tuple[ChunkNarrative, ...]
    reads: tuple[ChunkRead, ...]
    assignments: tuple[Assignment, ...]
    confirmations: tuple[Confirmation, ...]
    in_cluster: Mapping[str, bool]
    not_located: int


def assemble(
    merged: Merged,
    *,
    by_id: Mapping[str, ChunkCandidate],
    kinds: Mapping[str, KindAnswer],
    counted: Counted,
    inputs: ChunkInputs,
    support: SupportConfig,
) -> Assembled:
    """Return each merged narrative with its counts, status and supporting parents."""
    index, parents = inputs.chunks.index, inputs.chunks.parents
    narratives, reads, assignments, confirmations = [], [], [], []
    not_located = 0
    for rep, group in merged.groups.items():
        found = counted.shortlists[rep]
        rows = [(row, found.ranks.get(row), False) for row in found.exact]
        rows += [(row, rank, True) for row, rank in counted.samples.get(rep, ())]
        mine = [
            _read(
                rep,
                index.ids[row],
                rank=rank,
                sampled=sampled,
                counted=counted,
                parents=parents,
            )
            for row, rank, sampled in rows
        ]
        reads += mine
        exact = [r for r in mine if not r.sampled]
        totals = counting.count_totals(
            [
                CountedChunk(
                    chunk=r.chunk_id,
                    parent=r.parent_id,
                    sampled=r.sampled,
                    states=None if r.verdict is None else r.verdict == "states",
                    asked=r.asked,
                    confirmed=r.confirmed,
                )
                for r in mine
            ],
            tail_chunks=found.tail_size,
        )
        best = best_chunks(exact)
        for parent, read in sorted(best.items()):
            passage = locate(
                inputs.chunk_texts[read.chunk_id],
                inputs.texts[parent],
                passage_chars=support.passage_chars,
            )
            if passage is None:
                not_located += 1
                passage = passages.split(
                    inputs.texts[parent], passage_chars=support.passage_chars
                )[0]
            assignments.append(
                Assignment(
                    narrative_id=rep,
                    representative_id=parent,
                    status="answered",
                    verdict="states",
                    states=read.states,
                    disputes=None,
                    passage=passage,
                    decisions=0,
                    input_tokens=0,
                    output_tokens=0,
                )
            )
            confirmations.append(Confirmation(rep, parent, "answered", "states", 0, 0))
        narratives.append(
            _narrative(
                rep,
                group,
                by_id=by_id,
                kind=kinds[rep],
                counts=(totals, merged.merged_in[rep], found.depth),
                exact=exact,
                inputs=inputs,
                best=best,
                support=support,
            )
        )
    return Assembled(
        narratives=tuple(narratives),
        reads=tuple(reads),
        assignments=tuple(assignments),
        confirmations=tuple(confirmations),
        in_cluster={
            a.representative_id: in_cluster(inputs.info, a.representative_id)
            for a in assignments
        },
        not_located=not_located,
    )


def _read(
    rep: str,
    chunk: str,
    *,
    rank: int | None,
    sampled: bool,
    counted: Counted,
    parents: Mapping[str, str],
) -> ChunkRead:
    verdict = counted.verdicts[(rep, chunk)]
    return ChunkRead(
        narrative_id=rep,
        chunk_id=chunk,
        parent_id=parents[chunk],
        rank=rank,
        sampled=sampled,
        verdict=verdict.verdict,
        states=verdict.states,
        asked=counted.asked[(rep, chunk)],
        confirmed=counted.confirmed[(rep, chunk)],
    )


def _narrative(
    rep: str,
    group: Sequence[str],
    *,
    by_id: Mapping[str, ChunkCandidate],
    kind: KindAnswer,
    counts: tuple[Totals, int, int],
    exact: Sequence[ChunkRead],
    inputs: ChunkInputs,
    best: Mapping[str, ChunkRead],
    support: SupportConfig,
) -> ChunkNarrative:
    """Return a merged narrative.

    `counts` are its totals, its last merge round and the ranks it read.
    """
    totals, merge_round, read_depth = counts
    info = inputs.info
    known = [info[p] for p in best if p in info]
    sources = {i.source for i in known if i.source is not None}
    times: list[datetime] = [i.time for i in known if i.time is not None]
    first = by_id[rep]
    return ChunkNarrative(
        id=rep,
        sentence=first.sentence,
        list=first.list,
        scope=first.topic,
        cluster_id=first.cluster_id,
        cluster_ids=tuple(sorted({by_id[m].cluster_id for m in group})),
        topics=tuple(sorted({by_id[m].topic for m in group})),
        candidates=len(group),
        merge_round=merge_round,
        read_depth=read_depth,
        kind=kind,
        judgement=counting.judge_count(totals, settings=support),
        totals=totals,
        unclustered=sum(not in_cluster(info, p) for p in best),
        disputing=sum(r.verdict == "disputes" for r in exact),
        clusters=len({i.cluster_id for i in known if i.cluster_id is not None}),
        sources=len(sources) if inputs.with_sources else None,
        earliest=min(times) if times else None,
    )


def in_cluster(info: Mapping[str, MessageInfo], message_id: str) -> bool:
    """Tell whether a message is in a cluster; an unknown one is not."""
    known = info.get(message_id)
    return known is not None and known.cluster_id is not None

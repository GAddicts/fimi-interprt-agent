"""Chunk naming: which clusters are named, what is shown, and how candidates merge."""

import math

import numpy as np
import pytest
from attrs import define, field

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.index.search import ChunkIndex
from fimi_interprt_agent.pipeline.models.writers.base import WriteFailed, Written
from fimi_interprt_agent.pipeline.steps.naming import chunks
from fimi_interprt_agent.pipeline.steps.naming.chunks import (
    ChunkNamingConfig,
    Counted,
    Merged,
)
from fimi_interprt_agent.pipeline.steps.naming.steps import KindAnswer, NamingConfig
from fimi_interprt_agent.pipeline.steps.sampling.passages import Passage
from fimi_interprt_agent.pipeline.steps.support.counting import Shortlist
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Assignment,
    MessageInfo,
    SupportConfig,
)

NARRATIVE: list[chunks.ClaimList] = ["narratives"]
SETTINGS = NamingConfig(sample_size=3, candidates_per_cluster=2, events_per_cluster=1)
PARENTS = {"c1": "m1", "c2": "m1", "c3": "m2", "c4": "m3"}


def _describe(topics, chunk_ids=("c1", "c2", "c3", "c4"), **settings):
    return chunks.describe(
        "k",
        list(chunk_ids),
        parents=PARENTS,
        topics=topics,
        settings=ChunkNamingConfig(**settings),
    )


def test_a_cluster_mostly_on_a_topic_from_two_messages_is_named():
    found = _describe({"m1": "prices", "m2": "prices"})

    assert (found.on_topic_share, found.topic, found.parents, found.named) == (
        0.75,
        "prices",
        3,
        True,
    )


def test_a_cluster_below_the_on_topic_share_is_not_named():
    found = _describe({"m3": "prices"}, chunk_ids=("c1", "c2", "c4"))

    assert (round(found.on_topic_share, 2), found.named) == (0.33, False)


def test_a_cluster_from_too_few_messages_is_not_named():
    found = _describe({"m1": "prices"}, chunk_ids=("c1", "c2"))

    assert (found.parents, found.named) == (1, False)


def test_a_cluster_on_no_topic_is_not_named_whatever_the_share_rule():
    found = _describe({}, min_on_topic_share=0.0)

    assert (found.topic, found.named) == (None, False)


def test_the_leading_topic_breaks_ties_by_name():
    found = _describe(
        {"m1": "weather", "m2": "prices", "m3": "prices"},
        chunk_ids=("c1", "c3", "c4"),
    )

    assert found.topic == "prices"
    tied = _describe({"m1": "weather", "m2": "prices"}, chunk_ids=("c1", "c3"))
    assert tied.topic == "prices"


def test_the_writer_sees_one_chunk_per_message_first_then_the_rest_in_order():
    order = ["c1", "c2", "c3", "c4"]

    assert chunks.pick_shown(order, PARENTS, settings=SETTINGS) == ["c1", "c3", "c4"]
    wider = NamingConfig(sample_size=10)
    assert chunks.pick_shown(order, PARENTS, settings=wider) == [
        "c1",
        "c3",
        "c4",
        "c2",
    ]


def test_a_shown_chunk_carries_its_message_title_only_when_it_has_one():
    assert chunks.format_shown("Body.", "Headline", settings=SETTINGS) == (
        "[Title: Headline]\nBody."
    )
    assert chunks.format_shown("Body.", " ", settings=SETTINGS) == "Body."


def test_candidates_keep_the_list_they_came_in_and_their_limits():
    cluster = _describe({"m1": "prices", "m2": "prices"})
    written = Written(
        {"narratives": ["One.", "Two.", "Three."], "events": ["Four.", "Five."]}, 0, 0
    )

    found = chunks.parse_candidates(cluster, written, settings=SETTINGS)

    assert [(c.id, c.list, c.sentence, c.topic) for c in found] == [
        ("k-n1", "narratives", "One.", "prices"),
        ("k-n2", "narratives", "Two.", "prices"),
        ("k-e1", "events", "Four.", "prices"),
    ]


def test_a_reply_off_the_schema_fails():
    cluster = _describe({"m1": "prices", "m2": "prices"})

    with pytest.raises(WriteFailed):
        chunks.parse_candidates(
            cluster, Written({"events": []}, 0, 0), settings=SETTINGS
        )


def _at(*angles):
    return np.array([[math.cos(a), math.sin(a)] for a in angles])


def test_the_merge_shortlist_keeps_the_nearest_of_one_list_above_the_floor():
    ids = ["a", "b", "c", "d"]
    vectors = _at(0.0, 0.1, 0.2, 2.0)

    found = chunks.shortlist_pairs(
        ids,
        vectors,
        ["narratives", "narratives", "events", "narratives"],
        settings=ChunkNamingConfig(merge_neighbours=5, merge_similarity=0.6),
    )

    assert [(a, b) for a, b, _ in found] == [("a", "b")]
    assert found[0][2] == pytest.approx(math.cos(0.1))


def test_a_candidate_joins_the_largest_leader_judged_the_same():
    parents = {"a": {"p1", "p2"}, "b": {"p3"}, "c": {"p4", "p5", "p6"}, "d": {"p7"}}
    same = {"d": {"a", "c"}, "a": {"d"}, "c": {"d"}, "b": {"a"}}

    leader_of = chunks.group_by_leader(["a", "b", "c", "d"], same, parents)

    # `c` leads with the most parents, then `a`; `b` joins `a`, `d` the larger `c`.
    assert leader_of == {"c": "c", "a": "a", "b": "a", "d": "c"}


@define
class FakeJudge:
    """System 1 that says pairs of `same` state each other; records every pair."""

    same: set[frozenset[str]] = field(converter=lambda ps: {frozenset(p) for p in ps})
    asked: list[tuple[str, str]] = field(factory=list)

    def __call__(self, pairs):
        self.asked += list(pairs)
        return [(0.9, 0.8) if frozenset(p) in self.same else (0.9, 0.1) for p in pairs]


IDS = ["x1", "x2", "y1", "y2", "y3"]
# On a circle: x1 and x2 are twins, y1, y2 and y3 a little apart; with one
# neighbour each, round 1 never compares an x with a y.
VECTORS = _at(0.0, 0.05, 0.30, 0.35, 0.42)
PARENT_SETS = {
    "x1": {"p1", "p2", "p3"},
    "x2": {"p4"},
    "y1": {"p5", "p6"},
    "y2": {"p7"},
    "y3": {"p8"},
}
CHAIN = ChunkNamingConfig(merge_neighbours=1, merge_sure=0.9999, merge_rounds=3)


def _merge(judge, settings=CHAIN):
    return chunks.merge(
        IDS,
        vectors=VECTORS,
        lists=NARRATIVE * 5,
        parents=PARENT_SETS,
        judge=judge,
        settings=settings,
    )


def test_pairs_this_similar_are_the_same_without_asking():
    def never(pairs):
        raise AssertionError(f"asked {pairs}")

    merged = chunks.merge(
        ["a", "b"],
        vectors=_at(0.0, 0.0),
        lists=NARRATIVE * 2,
        parents={"a": {"p1"}, "b": {"p2"}},
        judge=never,
        settings=ChunkNamingConfig(),
    )

    assert merged.groups == {"a": ("a", "b")}
    assert [(p.asked, p.same, p.states_ab) for p in merged.pairs] == [
        (False, True, None)
    ]


def test_a_pair_is_the_same_only_when_both_ways_reach_the_threshold():
    def judge(pairs):
        return [(0.9, 0.7)] * len(pairs)

    settings = ChunkNamingConfig(merge_sure=0.9999)
    one_way = ChunkNamingConfig(merge_sure=0.9999, merge_threshold=0.75)
    args = {
        "vectors": _at(0.0, 0.5),
        "lists": NARRATIVE * 2,
        "parents": {"a": {"p"}, "b": {"q"}},
    }

    assert chunks.merge(["a", "b"], **args, judge=judge, settings=settings).groups == {
        "a": ("a", "b")
    }
    assert (
        len(chunks.merge(["a", "b"], **args, judge=judge, settings=one_way).groups) == 2
    )


def test_merging_stops_after_a_round_that_joins_nothing():
    merged = chunks.merge(
        ["a", "b"],
        vectors=_at(0.0, 1.5),
        lists=NARRATIVE * 2,
        parents={"a": {"p"}, "b": {"q"}},
        judge=FakeJudge(()),
        settings=ChunkNamingConfig(merge_rounds=5),
    )

    assert (merged.rounds, merged.pairs, len(merged.groups)) == (1, (), 2)


def test_a_joining_group_moves_only_the_members_judged_the_same_as_the_leader():
    judge = FakeJudge(same=[("x1", "x2"), ("y1", "y2"), ("y2", "y3"), ("x1", "y1")])

    merged = _merge(
        judge, ChunkNamingConfig(merge_neighbours=1, merge_sure=0.9999, merge_rounds=2)
    )

    # Round 2: y1's group joins x1's, but y2 is not the same as x1 and stays,
    # its own representative now that y1 has moved.
    assert merged.groups == {"x1": ("x1", "x2", "y1"), "y2": ("y2",), "y3": ("y3",)}
    member = [(p.a, p.b, p.same) for p in merged.pairs if p.kind == "member"]
    assert member == [("x1", "y2", False)]
    assert merged.merged_in == {"x1": 2, "y2": 0, "y3": 0}


def test_a_later_round_joins_groups_an_earlier_answer_called_the_same():
    judge = FakeJudge(same=[("x1", "x2"), ("y1", "y2"), ("y2", "y3"), ("x1", "y1")])

    merged = _merge(judge)

    assert merged.groups == {"x1": ("x1", "x2", "y1"), "y2": ("y2", "y3")}
    assert (merged.rounds, merged.merged_in) == (3, {"x1": 2, "y2": 3})
    # The pair y2, y3 was judged in round 1 and never asked again.
    assert len(judge.asked) == len(set(map(frozenset, judge.asked)))


def test_every_member_was_judged_the_same_as_its_own_representative():
    judge = FakeJudge(same=[("x1", "x2"), ("y1", "y2"), ("y2", "y3"), ("x1", "y1")])

    merged = _merge(judge)

    same = {frozenset((p.a, p.b)) for p in merged.pairs if p.same}
    for rep, group in merged.groups.items():
        assert all(frozenset((m, rep)) in same for m in group[1:])


def test_a_failed_judgement_is_not_the_same():
    merged = chunks.merge(
        ["a", "b"],
        vectors=_at(0.0, 0.5),
        lists=NARRATIVE * 2,
        parents={"a": {"p"}, "b": {"q"}},
        judge=lambda pairs: [None] * len(pairs),
        settings=ChunkNamingConfig(merge_sure=0.9999),
    )

    assert len(merged.groups) == 2
    assert [(p.asked, p.same) for p in merged.pairs] == [(True, False)]


def test_a_chunk_is_located_in_its_message_text_or_nowhere():
    parent = "First sentence. The chunk text here. Last."

    found = chunks.locate(" The chunk text here. ", parent, passage_chars=100)

    assert found is not None
    assert parent[found.start : found.end] == "The chunk text here."
    assert chunks.locate("Not in it.", parent, passage_chars=100) is None
    assert chunks.locate("  ", parent, passage_chars=100) is None


def _verdict(chunk, verdict, states):
    return Assignment(
        narrative_id="n",
        representative_id=chunk,
        status="answered" if verdict else "failed",
        verdict=verdict,
        states=states,
        disputes=0.0,
        passage=Passage(0, 1),
        decisions=1,
        input_tokens=0,
        output_tokens=0,
    )


CHUNK_IDS = ["k0", "k1", "k2", "k3"]
CHUNK_PARENTS = {"k0": "m1", "k1": "m1", "k2": "m2", "k3": "m3"}
CHUNK_TEXTS = {
    "k0": "Claim here.",
    "k1": "Other bit.",
    "k2": "Claim here.",
    "k3": "Tail chunk.",
}
EXACT = Shortlist(
    top=(0, 1, 2),
    own=(),
    depth=3,
    ranks={0: 0, 1: 1, 2: 2},
    tail=np.empty(0, dtype=np.intp),
    tail_ranks=np.empty(0, dtype=np.intp),
    tail_size=5,
)
COUNTED = Counted(
    verdicts={
        ("n", "k0"): _verdict("k0", "states", 0.9),
        ("n", "k1"): _verdict("k1", "unrelated", 0.1),
        ("n", "k2"): _verdict("k2", "states", 0.8),
        ("n", "k3"): _verdict("k3", "states", 0.7),
    },
    asked={("n", "k0"): True, ("n", "k1"): False, ("n", "k2"): True, ("n", "k3"): True},
    confirmed={
        ("n", "k0"): True,
        ("n", "k1"): None,
        ("n", "k2"): True,
        ("n", "k3"): True,
    },
    shortlists={"n": EXACT},
    samples={"n": [(3, 7)]},
    confirmations=(),
    at_most=10,
    decisions=4,
)


def _inputs(texts):
    index = search.build(CHUNK_IDS, np.eye(4), ["c", "c", "c", None])
    return chunks.ChunkInputs(
        chunks=ChunkIndex(index, CHUNK_PARENTS),
        chunk_texts=CHUNK_TEXTS,
        texts=texts,
        titles={},
        info={
            "m1": MessageInfo("a", "s1", None),
            "m2": MessageInfo(None, "s2", None),
        },
        topics={},
        with_sources=True,
    )


def _assemble(texts):
    return chunks.assemble(
        Merged(groups={"n": ("n", "o")}, merged_in={"n": 2}, rounds=2, pairs=()),
        by_id={
            "n": chunks.ChunkCandidate("n", "c", "prices", "narratives", "S one."),
            "o": chunks.ChunkCandidate("o", "d", "weather", "narratives", "S two."),
        },
        kinds={"n": KindAnswer("framing", 0.9)},
        counted=COUNTED,
        inputs=_inputs(texts),
        support=SupportConfig(min_support_texts=2),
    )


TEXTS = {
    "m1": "Intro. Claim here. Other bit.",
    "m2": "Claim here.",
    "m3": "Tail chunk.",
}


def test_the_chunks_read_come_exact_first_then_sampled():
    assert chunks.read_chunks({"n": EXACT}, {"n": [(3, 7)]}, CHUNK_IDS) == [
        ("n", "k0"),
        ("n", "k1"),
        ("n", "k2"),
        ("n", "k3"),
    ]


def test_a_parent_is_quoted_from_its_surest_confirmed_chunk():
    def read(chunk, parent, states, *, confirmed):
        return chunks.ChunkRead(
            "n",
            chunk,
            parent,
            0,
            sampled=False,
            verdict="states",
            states=states,
            asked=True,
            confirmed=confirmed,
        )

    reads = [
        read("k0", "m1", 0.6, confirmed=True),
        read("k1", "m1", 0.9, confirmed=True),
        read("k2", "m2", 0.99, confirmed=False),
    ]

    best = chunks.best_chunks(reads)

    assert {p: r.chunk_id for p, r in best.items()} == {"m1": "k1"}


def test_assembling_counts_the_exact_chunks_and_estimates_the_tail():
    assembled = _assemble(TEXTS)

    (narrative,) = assembled.narratives
    assert [(r.chunk_id, r.rank, r.sampled) for r in assembled.reads] == [
        ("k0", 0, False),
        ("k1", 1, False),
        ("k2", 2, False),
        ("k3", 7, True),
    ]
    totals = narrative.totals
    assert (totals.chunks_exact.value, totals.parents_exact.value) == (2, 2)
    assert (totals.chunks_exact.estimated, totals.tail_estimated) == (False, True)
    # The one sampled chunk states and confirms, from a new message: 5 of 5.
    assert totals.chunks_tail is not None and totals.parents_tail is not None
    assert (totals.chunks_tail.value, totals.parents_tail.value) == (5.0, 5.0)
    assert (narrative.judgement.status, narrative.merge_round) == ("selected", 2)
    assert narrative.read_depth == 3
    assert (narrative.cluster_ids, narrative.topics, narrative.candidates) == (
        ("c", "d"),
        ("prices", "weather"),
        2,
    )
    assert (narrative.unclustered, narrative.clusters, narrative.sources) == (1, 1, 2)


def test_each_confirmed_parent_is_supported_on_its_best_chunks_passage():
    assembled = _assemble(TEXTS)

    found = {
        a.representative_id: TEXTS[a.representative_id][a.passage.start : a.passage.end]
        for a in assembled.assignments
        if a.passage is not None
    }
    assert found == {"m1": "Claim here.", "m2": "Claim here."}
    assert all(c.confirmed for c in assembled.confirmations)
    assert dict(assembled.in_cluster) == {"m1": True, "m2": False}
    assert assembled.not_located == 0


def test_a_chunk_not_found_in_its_parent_falls_back_to_the_first_passage():
    assembled = _assemble(TEXTS | {"m2": "Reworded text."})

    passage = next(
        a.passage for a in assembled.assignments if a.representative_id == "m2"
    )
    assert (passage, assembled.not_located) == (Passage(0, 14), 1)


def test_an_unknown_message_is_in_no_cluster():
    info = {"m1": MessageInfo("a", None, None), "m2": MessageInfo(None, None, None)}

    assert [chunks.in_cluster(info, m) for m in ("m1", "m2", "m9")] == [
        True,
        False,
        False,
    ]


def test_a_chunk_cleaned_of_tags_and_emoji_is_placed_by_its_pieces():
    clean = "The council voted to close the old bridge on Monday after the flood. "
    clean += "Repairs will take a year and cost more than the town can pay."
    # The message holds a hashtag and an emoji the chunker dropped.
    parent = (
        "Intro line. " + clean[:70] + "#bridge \u26a0\ufe0f " + clean[70:] + " End."
    )

    found = chunks.locate(clean, parent, passage_chars=1000)

    assert found is not None
    assert parent[found.start : found.end].startswith(clean[:40])
    assert parent[found.start : found.end].endswith(clean[-40:])
    missing = "Nothing of this text is in that message at all."
    assert chunks.locate(missing, parent, passage_chars=1000) is None

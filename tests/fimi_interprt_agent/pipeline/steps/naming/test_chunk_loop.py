"""Chunk naming's calls: proposals per cluster, System 1 as pair judge, kinds, reads."""

from attrs import define, field

from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    Decision,
    DecisionFailed,
    Question,
)
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    Writer,
    WriterConfig,
    WriteRefused,
    WriteRequest,
    Written,
)
from fimi_interprt_agent.pipeline.steps.naming import chunk_loop
from fimi_interprt_agent.pipeline.steps.naming.chunks import ChunkCluster
from fimi_interprt_agent.pipeline.steps.naming.steps import NamingConfig, Prompt
from fimi_interprt_agent.pipeline.steps.support.steps import Candidate, SupportConfig

PROMPT = Prompt("propose", "propose", "p1")
NAMING = NamingConfig(candidates_per_cluster=1, events_per_cluster=1)


@define
class ShownWriter(Writer[WriterConfig]):
    """Writer that proposes a claim per request, refusing or failing on cue.

    A request showing `refuse` is refused, one showing `fail` fails.
    """

    requests: list[WriteRequest] = field(factory=list)

    def write(self, request: WriteRequest) -> Written:
        self.requests.append(request)
        if "refuse" in request.user:
            raise WriteRefused("policy")
        if "fail" in request.user:
            raise WriteFailed("bad reply")
        return Written(
            {"narratives": ["A claim.", "Another."], "events": ["An event."]}, 3, 2
        )


def _cluster(cid):
    return ChunkCluster(
        cid, chunks=2, parents=2, on_topic_share=1.0, topic="t", named=True
    )


def test_each_cluster_is_asked_once_and_traced_by_chunk_id():
    writer = ShownWriter(WriterConfig(kind="shown"))
    shown = {"k1": ["c1", "c2"], "k2": ["c3"], "k3": ["c4"]}
    texts = {"k1": ["one", "two"], "k2": ["fail"], "k3": ["refuse"]}

    proposed = chunk_loop.propose(
        [_cluster("k1"), _cluster("k2"), _cluster("k3")],
        shown,
        texts,
        writer=writer,
        prompt=PROMPT,
        settings=NAMING,
        concurrency=2,
    )

    assert len(writer.requests) == 3
    assert [(c.id, c.list) for c in proposed.candidates] == [
        ("k1-n1", "narratives"),
        ("k1-e1", "events"),
    ]
    assert [(r.cluster_id, r.message_ids, r.status) for r in proposed.trace] == [
        ("k1", ("c1", "c2"), "answered"),
        ("k2", ("c3",), "failed"),
        ("k3", ("c4",), "refused"),
    ]
    assert (proposed.failed, proposed.refused) == (1, 1)
    assert proposed.trace[0].input_tokens == 3


@define
class OneWayDecider(Decider[DeciderConfig]):
    """System 1 that says text `A` states anything, `B` states nothing; `X` fails."""

    def decide(self, state: str, question: Question) -> Decision:
        if state == "X":
            raise DecisionFailed("down")
        if question.name == "kind":
            answer = "event"
        else:
            answer = "states" if state == "A" else "unrelated"
        probabilities = {n: 0.9 if n == answer else 0.05 for n in question.answers}
        return Decision(answer, probabilities, 0.9, input_tokens=1, output_tokens=1)


def test_the_pair_judge_asks_both_ways_and_counts_its_decisions():
    judge = chunk_loop.PairJudge(
        {"a": "A", "b": "B", "x": "X"}, OneWayDecider(DeciderConfig(kind="one")), 2
    )

    found = judge([("a", "b"), ("a", "x")])

    # A read as a text states B; B read as a text does not state A.
    assert found == [(0.9, 0.05), None]
    assert (judge.decisions, judge.failed) == (4, 1)


def test_the_kind_of_each_sentence_comes_from_system_one():
    kinds, answers = chunk_loop.ask_kinds(
        {"n1": "A", "n2": "X"},
        decider=OneWayDecider(DeciderConfig(kind="one")),
        concurrency=2,
    )

    assert {i: k.kind for i, k in kinds.items()} == {"n1": "event", "n2": "unknown"}
    assert [a.status for a in answers] == ["answered", "failed"]


def test_each_pair_is_read_once_with_its_narrative():
    narratives = [Candidate("n1", "first", "t"), Candidate("n2", "second", "t")]

    read = chunk_loop.read_pairs(
        [("n1", "k1"), ("n2", "k1"), ("n2", "k2")],
        narratives,
        {"k1": "A", "k2": "B"},
        decider=OneWayDecider(DeciderConfig(kind="one")),
        settings=SupportConfig(),
        concurrency=2,
    )

    assert sorted((a.narrative_id, a.representative_id, a.verdict) for a in read) == [
        ("n1", "k1", "states"),
        ("n2", "k1", "states"),
        ("n2", "k2", "unrelated"),
    ]

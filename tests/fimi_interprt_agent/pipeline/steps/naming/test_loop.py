"""Naming one scope: proposals per cluster and round, assignment across the scope."""

import numpy as np
from attrs import define, field

from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    Decision,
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
from fimi_interprt_agent.pipeline.steps.naming import loop, steps
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    NamingConfig,
    Prompt,
    Prompts,
    Scope,
    ScopeCluster,
)
from fimi_interprt_agent.pipeline.steps.support.steps import SupportConfig, Unit

PROMPTS = Prompts(propose=Prompt("propose", "propose", "p1"), attribution=())
NAMING = NamingConfig(
    sample_size=4, rounds=2, min_uncovered=2, min_words=1, length_retries=0
)
SUPPORT = SupportConfig(min_support_texts=1, min_gain=1, generic_share=1.0)


@define
class KeywordDecider(Decider[DeciderConfig]):
    """Decider that says a text states a narrative when they share a word."""

    def decide(self, state: str, question: Question) -> Decision:
        sentence = question.instructions.split('"')[1]
        answer = "states" if set(sentence.split()) & set(state.split()) else "unrelated"
        probabilities = {name: float(name == answer) for name in question.answers}
        return Decision(answer, probabilities, 1.0, input_tokens=1, output_tokens=1)


@define
class EchoWriter(Writer[WriterConfig]):
    """Writer that proposes the first word of each shown text, and keeps requests.

    It fails every request that shows a text holding `fail`.
    """

    requests: list[WriteRequest] = field(factory=list)

    def write(self, request: WriteRequest) -> Written:
        self.requests.append(request)
        if "fail" in request.user:
            raise WriteFailed("bad reply")
        firsts = [
            line for line in request.user.splitlines() if line and line[0] != "<"
        ][:-1]
        claims = sorted({line.split()[0] for line in firsts})[:1]
        return Written({"narratives": claims}, input_tokens=4, output_tokens=2)


TEXTS = {
    "a1": "alpha one",
    "a2": "alpha two",
    "a3": "gamma three",
    "a4": "gamma four",
    "b1": "beta one",
    "b2": "alpha five",
}


def _scope(**texts: str) -> Scope:
    clusters = {}
    for rep in texts:
        clusters.setdefault(rep[0], []).append(Unit(rep, (rep,), rep[0]))
    return Scope(
        "t",
        tuple(
            ScopeCluster(cid, tuple(units), (), members=len(units))
            for cid, units in sorted(clusters.items())
        ),
    )


def _name(scope: Scope, texts, writer: Writer, naming=NAMING, prompts=PROMPTS):
    return loop.name_scope(
        scope,
        texts,
        writer=writer,
        decider=KeywordDecider(DeciderConfig(kind="keyword")),
        prompts=prompts,
        naming=naming,
        support=SUPPORT,
        info={},
        with_sources=False,
        concurrency=2,
        rngs={c: np.random.default_rng(0) for c in ("a", "b")},
    )


def test_every_text_of_the_scope_is_assigned_to_every_clusters_candidates():
    result = _name(_scope(**TEXTS), TEXTS, EchoWriter(WriterConfig(kind="echo")))

    round_one = [c for c in result.candidates if c.round == 1]
    assert [(c.cluster_id, c.sentence) for c in round_one] == [
        ("a", "alpha"),
        ("b", "alpha"),
    ]
    alpha_b = [a for a in result.assignments if a.narrative_id == "b-r1-1"]
    assert sorted(a.representative_id for a in alpha_b if a.supports) == [
        "a1",
        "a2",
        "b2",
    ]
    assert result.figures["b-r1-1"].clusters == 2


def test_the_second_round_proposes_only_from_uncovered_families():
    writer = EchoWriter(WriterConfig(kind="echo"))

    result = _name(_scope(**TEXTS), TEXTS, writer)

    second = [t for t in result.trace if t.round == 2]
    assert [(t.cluster_id, sorted(t.message_ids)) for t in second] == [
        ("a", ["a3", "a4"])
    ]
    assert [c.sentence for c in result.candidates if c.round == 2] == ["gamma"]


def test_a_failed_writer_call_marks_its_round_and_the_loop_goes_on():
    texts = {**TEXTS, "a1": "fail one", "a2": "fail two"}
    naming = NamingConfig(sample_size=4, rounds=1, min_words=1, length_retries=0)

    result = _name(
        _scope(**texts), texts, EchoWriter(WriterConfig(kind="echo")), naming
    )

    assert [(p.cluster_id, p.status) for p in result.proposals] == [
        ("a", "failed"),
        ("b", "proposed"),
    ]
    assert [c.cluster_id for c in result.candidates] == ["b"]
    assert result.trace[0].status == "failed"


def test_a_cluster_with_one_text_proposes_nothing():
    texts = {"a1": "alpha one", "b1": "beta one", "b2": "beta two"}

    result = _name(_scope(**texts), texts, EchoWriter(WriterConfig(kind="echo")))

    assert result.proposals[0].status == "too_few"


@define
class RepliesWriter(Writer[WriterConfig]):
    """Writer that returns its claim lists in turn, the last one again after."""

    replies: list[list[str]]
    calls: int = 0

    def write(self, request: WriteRequest) -> Written:
        self.calls += 1
        claims = self.replies[min(self.calls, len(self.replies)) - 1]
        return Written({"narratives": claims}, input_tokens=4, output_tokens=2)


@define
class RefusingWriter(Writer[WriterConfig]):
    """Writer that declines every request."""

    def write(self, request: WriteRequest) -> Written:
        raise WriteRefused("bio")


ONE_CLUSTER = {"a1": "alpha one", "a2": "alpha two"}
LENGTH = NamingConfig(sample_size=4, rounds=1, min_words=2, length_retries=2)


def _replies(*replies: list[str]) -> RepliesWriter:
    return RepliesWriter(WriterConfig(kind="replies"), list(replies))


def test_an_off_length_claim_is_asked_again_and_the_retry_is_traced():
    result = _name(
        _scope(**ONE_CLUSTER),
        ONE_CLUSTER,
        _replies(["alpha"], ["alpha one"]),
        LENGTH,
    )

    assert [t.retry for t in result.trace] == [None, "length"]
    assert [c.sentence for c in result.candidates] == ["alpha one"]


def test_an_attributing_claim_is_asked_again_once_and_the_last_kept():
    prompts = steps.Prompts(
        propose=PROMPTS.propose, attribution=steps.parse_phrases("propaganda\n")
    )

    result = _name(
        _scope(**ONE_CLUSTER),
        ONE_CLUSTER,
        _replies(["alpha propaganda"]),
        LENGTH,
        prompts,
    )

    assert [t.retry for t in result.trace] == [None, "attribution"]
    assert [c.sentence for c in result.candidates] == ["alpha propaganda"]


def test_retries_count_toward_the_call_budget_which_ends_the_round():
    naming = NamingConfig(
        sample_size=4, rounds=1, min_words=2, length_retries=2, max_calls_per_cluster=2
    )

    result = _name(_scope(**ONE_CLUSTER), ONE_CLUSTER, _replies(["alpha"]), naming)

    assert len(result.trace) == 2
    assert [p.status for p in result.proposals] == ["budget"]
    assert result.candidates == ()


def test_a_refused_writer_call_ends_the_round_as_refused():
    result = _name(
        _scope(**ONE_CLUSTER),
        ONE_CLUSTER,
        RefusingWriter(WriterConfig(kind="no")),
        LENGTH,
    )

    assert [p.status for p in result.proposals] == ["refused"]
    assert (result.trace[0].status, result.trace[0].detail) == ("refused", "bio")


def test_the_trace_holds_message_ids_and_never_a_text():
    result = _name(_scope(**TEXTS), TEXTS, EchoWriter(WriterConfig(kind="echo")))

    for record in result.trace:
        assert set(record.message_ids) <= set(TEXTS)
        assert not set(TEXTS.values()) & set(record.message_ids)

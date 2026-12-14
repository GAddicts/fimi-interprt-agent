"""Naming one scope: proposals per cluster and round, assignment across the scope."""

import numpy as np
import pytest
from attrs import define, field

from fimi_interprt_agent.pipeline.models.decisions.asking import DecisionsFailedError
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
from fimi_interprt_agent.pipeline.steps.naming import loop, steps
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    NamingConfig,
    Prompt,
    Prompts,
    Scope,
    ScopeCluster,
    StageDecisions,
)
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Judgement,
    SupportConfig,
    Unit,
)

PROMPTS = Prompts(propose=Prompt("propose", "propose", "p1"), attribution=())
NAMING = NamingConfig(
    sample_size=4, rounds=2, min_uncovered=2, min_words=1, length_retries=0
)
SUPPORT = SupportConfig(min_support_texts=1, min_gain=1, generic_share=1.0)


@define
class KeywordDecider(Decider[DeciderConfig]):
    """Decider that says a text states a narrative when they share a word.

    A sentence that starts with "event" is an event report, any other a framing.
    """

    def decide(self, state: str, question: Question) -> Decision:
        if question.name == "kind":
            answer = "event" if state.startswith("event") else "framing"
        else:
            sentence = question.instructions.split('"')[1]
            shared = set(sentence.split()) & set(state.split())
            answer = "states" if shared else "unrelated"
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


# Clusters a and c both give "alpha", b gives "beta"; a and c are no neighbours.
SCOPED_TEXTS = {
    "a1": "alpha one",
    "a2": "alpha two",
    "b1": "beta one",
    "b2": "beta six",
    "c1": "alpha three",
    "c2": "alpha four",
    "u1": "alpha five",
    "u2": "beta two",
}
NEIGHBOURS = {"a": ("b",), "b": ("a",), "c": ("b",)}
ONE_ROUND = NamingConfig(sample_size=4, rounds=1, min_words=1, length_retries=0)


def _scoped(neighbours, unclustered=(), texts=SCOPED_TEXTS) -> Scope:
    clusters = {}
    for rep in texts:
        if rep[0] != "u":
            clusters.setdefault(rep[0], []).append(Unit(rep, (rep,), rep[0]))
    return Scope(
        "t",
        tuple(
            ScopeCluster(cid, tuple(units), (), len(units), neighbours[cid])
            for cid, units in sorted(clusters.items())
        ),
        unclustered=tuple(Unit(rep, (rep,)) for rep in unclustered),
    )


def _name_scoped(
    scope: Scope,
    support=SUPPORT,
    *,
    decider=None,
    max_failed_share=1.0,
    texts=SCOPED_TEXTS,
    max_decisions=None,
):
    return loop.name_scope(
        scope,
        texts,
        writer=EchoWriter(WriterConfig(kind="echo")),
        decider=decider or KeywordDecider(DeciderConfig(kind="keyword")),
        prompts=PROMPTS,
        naming=ONE_ROUND,
        support=support,
        info={},
        with_sources=False,
        concurrency=2,
        rngs={c: np.random.default_rng(0) for c in "abcz"},
        max_failed_share=max_failed_share,
        max_decisions=max_decisions,
    )


def _compared(result, narrative_id: str) -> list[str]:
    return sorted(
        a.representative_id
        for a in result.assignments
        if a.narrative_id == narrative_id
    )


def test_stage_a_compares_a_candidate_only_with_its_neighbourhood():
    # Nothing has enough support to be picked, so no stage B follows.
    result = _name_scoped(_scoped(NEIGHBOURS), SupportConfig(min_support_texts=9))

    assert _compared(result, "c-r1-1") == ["b1", "b2", "c1", "c2"]
    assert _compared(result, "a-r1-1") == ["a1", "a2", "b1", "b2"]
    assert result.decisions == StageDecisions(kinds=3, stage_a=12)


def test_without_neighbourhoods_stage_a_compares_every_candidate_with_the_topic():
    result = _name_scoped(
        _scoped(dict.fromkeys("abc")), SupportConfig(min_support_texts=9)
    )

    assert _compared(result, "c-r1-1") == ["a1", "a2", "b1", "b2", "c1", "c2"]


def test_stage_b_completes_picked_candidates_and_can_turn_one_redundant():
    result = _name_scoped(_scoped(NEIGHBOURS))

    assert _compared(result, "c-r1-1") == ["a1", "a2", "b1", "b2", "c1", "c2"]
    assert result.figures["a-r1-1"].families == 4
    assert result.judgements["a-r1-1"].status == "selected"
    assert result.judgements["c-r1-1"] == Judgement("redundant", covered_by="a-r1-1")
    # Each of the three picked candidates lacked the two texts of one cluster.
    assert result.decisions.stage_b == 6


def test_stage_b_completes_the_most_supported_picks_first_within_the_budget():
    # Cluster c holds three "alpha" texts, so its candidate has the most support.
    texts = {**SCOPED_TEXTS, "c3": "alpha seven"}
    scope = _scoped(NEIGHBOURS, texts=texts)
    # Stage A: three candidates against neighbourhoods of 4, 4 and 5 texts.
    stage_a = 4 + 4 + 5

    result = _name_scoped(scope, texts=texts, max_decisions=stage_a + 3)

    assert result.decisions.stage_b == 2
    assert _compared(result, "c-r1-1") == ["a1", "a2", "b1", "b2", "c1", "c2", "c3"]
    assert result.incomplete == frozenset({"a-r1-1", "b-r1-1"})
    assert _compared(result, "a-r1-1") == ["a1", "a2", "b1", "b2"]


def test_without_a_budget_every_pick_is_complete():
    result = _name_scoped(_scoped(NEIGHBOURS), max_decisions=None)

    assert result.incomplete == frozenset()


def test_texts_in_no_cluster_are_compared_only_with_selected_narratives():
    result = _name_scoped(_scoped(NEIGHBOURS, unclustered=("u1", "u2")))

    selected = sorted(c for c, j in result.judgements.items() if j.status == "selected")
    outside = {
        a.narrative_id for a in result.assignments if a.representative_id == "u1"
    }
    assert outside == set(selected) == {"a-r1-1", "b-r1-1"}
    assert result.figures["a-r1-1"].unclustered == 1
    assert result.unclustered_covered == frozenset({"u1", "u2"})
    assert "u1" not in result.covered


@define
class DownDecider(Decider[DeciderConfig]):
    """Decider whose every call fails, as when its server is unreachable."""

    def decide(self, state: str, question: Question) -> Decision:
        raise DecisionFailed("ConnectError: connection refused")


def test_too_many_failed_kind_calls_stop_the_scope():
    with pytest.raises(
        DecisionsFailedError,
        match="3 of 3 System 1 decisions failed while judging the kinds",
    ):
        _name_scoped(
            _scoped(NEIGHBOURS),
            decider=DownDecider(DeciderConfig(kind="down")),
            max_failed_share=0.02,
        )


@define
class NoKindDecider(KeywordDecider):
    """Keyword decider whose every kind call fails."""

    def decide(self, state: str, question: Question) -> Decision:
        if question.name == "kind":
            raise DecisionFailed("ReadTimeout: timed out")
        return super().decide(state, question)


def test_a_candidate_whose_kind_call_failed_is_of_kind_unknown():
    result = _name_scoped(
        _scoped(NEIGHBOURS), decider=NoKindDecider(DeciderConfig(kind="nokind"))
    )

    assert {result.kind(c.id) for c in result.candidates} == {"unknown"}
    assert result.kinds["a-r1-1"] == steps.KindAnswer("unknown", None)


def test_a_cluster_covered_only_by_event_reports_gets_another_round():
    texts = {"a1": "event one", "a2": "event two"}

    result = _name(_scope(**texts), texts, EchoWriter(WriterConfig(kind="echo")))

    assert [(p.round, p.status) for p in result.proposals] == [
        (1, "proposed"),
        (2, "proposed"),
    ]


def test_coverage_is_reported_for_each_kind_and_for_all_together():
    texts = {"a1": "alpha one", "a2": "alpha two", "b1": "event one", "b2": "event x"}
    naming = NamingConfig(sample_size=4, rounds=1, min_words=1, length_retries=0)
    result = _name(_scope(**texts), texts, EchoWriter(WriterConfig(kind="e")), naming)

    clusters = [steps.cluster_figures(c, 2, result) for c in ("a", "b")]
    summary = steps.summarise([result], clusters, elapsed_s=1.0)

    assert summary.family_coverage == 1.0
    assert summary.coverage_by_kind["framing"].family_coverage == 0.5
    assert summary.coverage_by_kind["event"].family_coverage == 0.5
    assert [(c.covered_share_framing, c.covered_share_event) for c in clusters] == [
        (1.0, 0.0),
        (0.0, 1.0),
    ]
    assert summary.candidates_by_kind["event"]["selected"] == 1


# Clusters a and b are neighbours; z holds 200 texts outside their neighbourhood,
# so the picks of a and b each have 200 stage B texts, a tenth of which is below
# the sample's floor of 100, and z's pick has 2.
def _wide(z_word: str) -> dict[str, str]:
    return {
        "a1": "alpha one",
        "a2": "alpha two",
        "b1": "beta one",
        "b2": "beta two",
        **{f"z{k:03}": f"zeta {z_word} {k}" for k in range(200)},
    }


WIDE_NEIGHBOURS = {"a": ("b",), "b": ("a",), "z": ("b",)}
TENTH = SupportConfig(
    min_support_texts=1, min_gain=1, generic_share=1.0, stage_b_sample_share=0.1
)


def _name_wide(texts, *, support=SUPPORT, max_decisions=None):
    return _name_scoped(
        _scoped(WIDE_NEIGHBOURS, texts=texts),
        support,
        texts=texts,
        max_decisions=max_decisions,
    )


def test_by_default_every_pick_is_compared_with_its_whole_topic():
    texts = _wide("plain")

    result = _name_wide(texts)

    assert len(_compared(result, "b-r1-1")) == 204
    assert result.sampled == frozenset()
    assert result.decisions.stage_b == 200 + 200 + 2


def test_a_pick_its_sample_does_not_state_is_marked_sampled_and_asked_no_more():
    texts = _wide("plain")

    result = _name_wide(texts, support=TENTH)

    # Stage A read b's four neighbourhood texts, the sample 100 of z's 200.
    assert len(_compared(result, "b-r1-1")) == 4 + 100
    assert result.sampled == frozenset({"a-r1-1", "b-r1-1"})
    assert result.decisions.stage_b == 100 + 100 + 2
    assert result.assignments == _name_wide(texts, support=TENTH).assignments


def test_a_pick_its_sample_states_gets_the_support_it_gets_without_the_rule():
    texts = _wide("alpha")

    whole = _name_wide(texts)
    sampled = _name_wide(texts, support=TENTH)

    assert sampled.figures["a-r1-1"] == whole.figures["a-r1-1"]
    assert sampled.figures["a-r1-1"].families == 202
    assert sampled.sampled == frozenset({"b-r1-1"})


def test_the_budget_bounds_the_sample_and_the_rest_together():
    texts = _wide("alpha")
    # Stage A: a and b against 4 texts each, z against its 200 and b's 2. The
    # samples then take 100 + 100 + 2, which leaves too little for a's rest.
    stage_a = 4 + 4 + 202
    budget = stage_a + 210

    result = _name_wide(texts, support=TENTH, max_decisions=budget)

    assert result.decisions.stage_a + result.decisions.stage_b <= budget
    assert result.incomplete == frozenset({"a-r1-1"})
    assert result.sampled == frozenset({"b-r1-1"})


@define
class CountingDecider(KeywordDecider):
    """`KeywordDecider` that counts the calls of its batch method."""

    batches: list[int] = field(factory=list)

    def decide_all(self, state: str, questions) -> list[Decision]:
        self.batches.append(len(questions))
        return super().decide_all(state, questions)


def _one_group_per_candidate(lacking):
    return [([candidate], list(units)) for candidate, units in lacking if units]


def test_stage_b_asks_each_text_once_about_every_pick_that_lacks_it(monkeypatch):
    # The picks of a and b both lack z's 200 texts; z's pick lacks a1 and a2.
    texts = _wide("plain")
    scope = _scoped(WIDE_NEIGHBOURS, texts=texts)
    by_text = CountingDecider(DeciderConfig(kind="keyword"))
    by_candidate = CountingDecider(DeciderConfig(kind="keyword"))

    result = _name_scoped(scope, texts=texts, decider=by_text)
    monkeypatch.setattr(steps, "text_groups", _one_group_per_candidate)
    before = _name_scoped(scope, texts=texts, decider=by_candidate)

    assert (result.assignments, len(by_candidate.batches) - len(by_text.batches)) == (
        before.assignments,
        200,
    )

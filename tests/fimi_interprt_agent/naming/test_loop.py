"""Naming one cluster: tests, revisions, confirmation, second claims, stops, trace."""

import json

import numpy as np
from attrs import asdict, define

from fimi_interprt_agent.decisions.base import (
    Decider,
    DeciderConfig,
    Decision,
    Question,
)
from fimi_interprt_agent.naming import loop
from fimi_interprt_agent.naming.steps import NamingConfig, Prompt, Prompts
from fimi_interprt_agent.sampling.sets import SampleSets
from fimi_interprt_agent.writers.base import (
    Writer,
    WriterConfig,
    WriteRefused,
    WriteRequest,
    WriterFactory,
    Written,
)

PROMPTS = Prompts(
    name=Prompt(name="name", text="name it", version="n1"),
    revise=Prompt(name="revise", text="revise it", version="r1"),
    second_claim=Prompt(name="second_claim", text="name the rest", version="s1"),
)


@define
class KeywordReader(Decider[DeciderConfig]):
    """Reader that says a text states a sentence when they share a word."""

    def decide(self, state: str, question: Question) -> Decision:
        sentence = question.instructions.split('"')[1]
        answer = "states" if set(sentence.split()) & set(state.split()) else "unrelated"
        probabilities = {name: float(name == answer) for name in question.answers}
        return Decision(answer, probabilities, 1.0, input_tokens=3, output_tokens=1)


@define
class RefusingWriter(Writer[WriterConfig]):
    """Writer that declines every request."""

    def write(self, request: WriteRequest) -> Written:
        raise WriteRefused("bio")


def _ids(prefix: str, n: int) -> tuple[str, ...]:
    return tuple(f"{prefix}{i:02d}" for i in range(n))


def _cluster(
    *,
    revise: dict[str, str],
    confirm: dict[str, str],
    status: str = "sampled",
) -> tuple[SampleSets, dict[str, str]]:
    """Return sets with 5 reading members and 10 far messages, and every text."""
    texts = {
        **{m: f"alpha {m}" for m in _ids("read", 5)},
        **{f: f"gamma {f}" for f in _ids("far", 10)},
        **revise,
        **confirm,
    }
    sets = SampleSets(
        cluster_id="c1",
        status=status,  # pyright: ignore[reportArgumentType]
        families=40,
        reading=_ids("read", 5),
        revise=tuple(sorted(revise)),
        confirm=tuple(sorted(confirm)),
        far=_ids("far", 10),
    )
    return sets, texts


def _members(prefix: str, n: int, word: str) -> dict[str, str]:
    return {m: f"{word} {m}" for m in _ids(prefix, n)}


def _name(sets, texts, *replies: str, writer: Writer | None = None, **settings):
    if writer is None:
        writer = WriterFactory.from_config(
            {"kind": "scripted", "replies": [{"narrative": r} for r in replies]}
        )
    return loop.name_cluster(
        sets,
        texts,
        writer=writer,
        reader=KeywordReader(DeciderConfig(kind="keyword")),
        prompts=PROMPTS,
        settings=NamingConfig(**settings),
        concurrency=4,
        rng=np.random.default_rng(0),
    )


def _coherent_cluster():
    return _cluster(
        revise=_members("rev", 10, "alpha"), confirm=_members("con", 20, "alpha")
    )


def test_cluster_whose_first_sentence_passes_is_confirmed_without_revision():
    sets, texts = _coherent_cluster()

    result = _name(sets, texts, "alpha")

    assert (result.outcome, result.narrative, result.revisions) == (
        "confirmed",
        "alpha",
        0,
    )
    assert result.coverage is not None
    assert (result.coverage.share, result.coverage.count) == (1.0, 20)
    assert result.specificity is not None
    assert result.specificity.share == 1.0
    assert result.model_calls == 1 + 20 + 20


def test_revision_turns_failing_sentence_into_passing_one():
    sets, texts = _coherent_cluster()

    result = _name(sets, texts, "alpha gamma", "alpha")

    assert (result.outcome, result.narrative, result.revisions) == (
        "confirmed",
        "alpha",
        1,
    )
    revise = [r for r in result.trace if r.step == "revise"]
    assert revise[0].prompt_version == "r1"
    assert set(revise[0].message_ids) == set(sets.far)


def test_exhausted_revisions_keep_best_candidate():
    sets, texts = _coherent_cluster()

    result = _name(sets, texts, "gamma", "delta", "alpha gamma")

    assert (result.revisions, result.narrative) == (2, "delta")
    assert result.specificity is not None
    assert result.specificity.share == 1.0


def test_one_test_set_cluster_skips_test_and_asks_far_set_at_confirmation():
    sets, texts = _cluster(
        revise={}, confirm=_members("con", 20, "alpha"), status="one_test_set"
    )

    result = _name(sets, texts, "alpha")

    assert result.outcome == "confirmed"
    assert {record.step for record in result.trace} == {"name", "confirm"}
    assert result.specificity is not None
    assert result.specificity.count == 10


def test_too_small_cluster_makes_no_call():
    sets = SampleSets(cluster_id="c1", status="too_small", families=3)

    result = _name(sets, {}, "alpha")

    assert (result.outcome, result.model_calls, result.narrative) == (
        "too_small",
        0,
        None,
    )


def test_failed_confirmation_with_coherent_rejected_group_ends_with_two_claims():
    confirm = {**_members("con", 10, "alpha"), **_members("oth", 10, "beta")}
    sets, texts = _cluster(revise=_members("rev", 10, "alpha"), confirm=confirm)

    result = _name(sets, texts, "alpha", "beta")

    assert (result.outcome, result.narrative, result.second_narrative) == (
        "two_claims",
        "alpha",
        "beta",
    )


def test_failed_confirmation_with_incoherent_rejected_group_ends_low_coverage():
    scattered = {m: f"word{i} {m}" for i, m in enumerate(_ids("oth", 10))}
    confirm = {**_members("con", 10, "alpha"), **scattered}
    sets, texts = _cluster(revise=_members("rev", 10, "alpha"), confirm=confirm)

    result = _name(sets, texts, "alpha", "beta")

    assert (result.outcome, result.second_narrative) == ("low_coverage", None)
    assert any(record.step == "second_test" for record in result.trace)


def test_writer_refusal_ends_cluster_as_refused():
    sets, texts = _coherent_cluster()

    result = _name(sets, texts, writer=RefusingWriter(WriterConfig(kind="refusing")))

    assert (result.outcome, result.narrative) == ("refused", None)
    assert [(r.status, r.detail) for r in result.trace] == [("refused", "bio")]


def test_call_budget_ends_cluster_with_best_sentence_so_far():
    sets, texts = _coherent_cluster()

    result = _name(sets, texts, "alpha", max_calls_per_cluster=30)

    assert (result.outcome, result.narrative, result.coverage) == (
        "budget",
        "alpha",
        None,
    )
    assert result.model_calls == 21


def test_trace_holds_message_ids_and_never_a_text():
    revise = {m: f"alpha secret{m}" for m in _ids("rev", 10)}
    confirm = {m: f"alpha secret{m}" for m in _ids("con", 20)}
    sets, texts = _cluster(revise=revise, confirm=confirm)

    result = _name(sets, texts, "alpha")

    dumped = json.dumps([asdict(record) for record in result.trace])
    assert "secret" not in dumped
    assert "alpha read00" not in dumped
    shown = {m for record in result.trace for m in record.message_ids}
    assert shown == {*sets.reading, *sets.revise, *sets.confirm, *sets.far}

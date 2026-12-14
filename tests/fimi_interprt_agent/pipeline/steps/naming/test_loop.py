"""Naming one cluster: tests, revisions, confirmation, second claims, stops, trace."""

import json

import numpy as np
from attrs import asdict, define, evolve, field

from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    Decision,
    Question,
)
from fimi_interprt_agent.pipeline.models.writers.base import (
    Writer,
    WriterConfig,
    WriteRefused,
    WriteRequest,
    WriterFactory,
    Written,
)
from fimi_interprt_agent.pipeline.steps.naming import loop, steps
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    NamingConfig,
    Prompt,
    Prompts,
)
from fimi_interprt_agent.pipeline.steps.sampling.sets import SampleSets

PROMPTS = Prompts(
    name=Prompt(name="name", text="name it", version="n1"),
    revise=Prompt(name="revise", text="revise it", version="r1"),
    second_claim=Prompt(name="second_claim", text="name the rest", version="s1"),
    attribution=(),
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


@define
class RecordingWriter(Writer[WriterConfig]):
    """Writer that returns its sentences in turn and keeps each request."""

    sentences: list[str]
    requests: list[WriteRequest] = field(factory=list)

    def write(self, request: WriteRequest) -> Written:
        self.requests.append(request)
        sentence = self.sentences[min(len(self.requests), len(self.sentences)) - 1]
        return Written({"narrative": sentence}, input_tokens=5, output_tokens=2)


def _recording(*sentences: str) -> RecordingWriter:
    return RecordingWriter(WriterConfig(kind="recording"), list(sentences))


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


def _name(
    sets,
    texts,
    *replies: str,
    writer: Writer | None = None,
    prompts: Prompts = PROMPTS,
    **settings,
):
    """Name the cluster; one-word sentences pass the length check unless overridden."""
    if writer is None:
        writer = WriterFactory.from_config(
            {"kind": "scripted", "replies": [{"narrative": r} for r in replies]}
        )
    return loop.name_cluster(
        sets,
        texts,
        writer=writer,
        reader=KeywordReader(DeciderConfig(kind="keyword")),
        prompts=prompts,
        settings=NamingConfig(**{"min_words": 1, **settings}),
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


def _writes(result):
    return [(r.step, r.retry, r.narrative) for r in result.trace if r.is_write]


def test_too_long_sentence_is_asked_again_and_retry_is_traced_and_counted():
    sets, texts = _coherent_cluster()
    writer = _recording("alpha one two three", "alpha")

    result = _name(sets, texts, writer=writer, max_words=2)

    assert _writes(result) == [
        ("name", None, "alpha one two three"),
        ("name", "length", "alpha"),
    ]
    assert writer.requests[1].user.startswith(writer.requests[0].user)
    assert "It has 4 words; the sentence must have 1 to 2 words." in (
        writer.requests[1].user
    )
    assert result.model_calls == 2 + 20 + 20
    assert result.check is not None
    assert (result.narrative, result.check.length_ok) == ("alpha", True)


def test_length_retry_counts_toward_call_budget():
    sets, texts = _coherent_cluster()

    result = _name(
        sets,
        texts,
        writer=_recording("alpha one two three", "alpha"),
        max_words=2,
        max_calls_per_cluster=21,
    )

    assert (result.outcome, result.model_calls) == ("budget", 2)


def test_exhausted_length_retries_keep_last_sentence_with_length_not_ok():
    sets, texts = _coherent_cluster()
    writer = _recording("alpha one two", "alpha two three", "alpha three four")

    result = _name(sets, texts, writer=writer, max_words=2, length_retries=2)

    assert [retry for _, retry, _ in _writes(result)] == [None, "length", "length"]
    assert result.check is not None
    assert (result.outcome, result.narrative) == ("confirmed", "alpha three four")
    assert (result.check.words, result.check.length_ok) == (3, False)


def test_attributing_sentence_is_asked_again_once_then_kept_and_flagged():
    sets, texts = _coherent_cluster()
    prompts = evolve(PROMPTS, attribution=steps.parse_phrases("propaganda"))
    writer = _recording("alpha propaganda", "alpha Propaganda again")

    result = _name(sets, texts, writer=writer, prompts=prompts)

    assert _writes(result) == [
        ("name", None, "alpha propaganda"),
        ("name", "attribution", "alpha Propaganda again"),
    ]
    assert 'It contains "propaganda"' in writer.requests[1].user
    assert result.check is not None
    assert result.check.attribution_pattern == "propaganda"


def test_attribution_retry_that_drops_wording_leaves_no_flag():
    sets, texts = _coherent_cluster()
    prompts = evolve(PROMPTS, attribution=steps.parse_phrases("propaganda"))

    result = _name(
        sets, texts, writer=_recording("alpha propaganda", "alpha"), prompts=prompts
    )

    assert result.check is not None
    assert (result.narrative, result.check.attribution_pattern) == ("alpha", None)


def test_revision_shows_at_most_capped_rejected_members_and_outside_messages():
    sets, texts = _cluster(
        revise=_members("rev", 10, "beta"), confirm=_members("con", 20, "beta")
    )
    writer = _recording("gamma", "beta")

    _name(sets, texts, writer=writer, max_revise_members=4, max_revise_outside=3)

    revise_user = writer.requests[1].user
    assert (revise_user.count("<member "), revise_user.count("<outside ")) == (4, 3)
    assert "Coverage is too low: 0 of 10" in revise_user
    assert "Specificity is too low: 10 of 10" in revise_user

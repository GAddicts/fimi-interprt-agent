"""System 1 reads each family once; System 2 answers a small lead; a count drops."""

import threading
from collections import Counter
from collections.abc import Mapping

import pytest
from attrs import define, field

from fimi_interprt_agent.pipeline.inputs.taxonomies.schema import (
    NoiseCategory,
    Subtopic,
    Taxonomy,
    Topic,
)
from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    Decision,
    DecisionFailed,
    Question,
)
from fimi_interprt_agent.pipeline.steps.placement import loop
from fimi_interprt_agent.pipeline.steps.placement.steps import PlacementConfig
from fimi_interprt_agent.pipeline.steps.sampling.families import Family

TAXONOMY = Taxonomy(
    topics=(
        Topic(
            id="mob",
            name="Mobilization",
            definition="coercive recruitment",
            subtopics=(
                Subtopic(id="tcc", name="TCC", definition="street detentions"),
                Subtopic(id="law", name="Law", definition="the law"),
            ),
        ),
        Topic(id="esc", name="Escalation", definition="escalating Ukraine"),
    ),
    noise=(NoiseCategory(id="sports", definition="match reports"),),
)
SETTINGS = PlacementConfig(
    messages_per_cluster=2, cutoff=0.5, min_on_topic_texts=2, ask_system_two=True
)


@define
class AnsweringDecider(Decider[DeciderConfig]):
    """Decider that gives, per question name, one answer with probability `top`.

    `by_text` overrides the answer for a text; a question missing from `answers`
    fails. Calls are counted per question name, and the texts and the last question
    asked are kept.
    """

    answers: Mapping[str, str] = field(factory=dict)
    by_text: Mapping[str, str] = field(factory=dict)
    top: float = 1.0
    calls: Counter[str] = field(factory=Counter, init=False)
    states: list[str] = field(factory=list, init=False)
    asked: dict[str, Question] = field(factory=dict, init=False)
    _lock: threading.Lock = field(factory=threading.Lock, init=False)

    def decide(self, state: str, question: Question) -> Decision:
        with self._lock:
            self.calls[question.name] += 1
            self.states.append(state)
            self.asked[question.name] = question
        if question.name not in self.answers:
            raise DecisionFailed("no answer scripted")
        answer = self.by_text.get(state, self.answers[question.name])
        rest = (1 - self.top) / (len(question.answers) - 1)
        probabilities = {
            name: self.top if name == answer else rest for name in question.answers
        }
        return Decision(answer, probabilities, 0.0, 2, 1, decided_by=self.config.kind)


def _decider(kind: str, top: float = 1.0, by_text=None, **answers: str):
    return AnsweringDecider(
        DeciderConfig(kind=kind), answers=answers, by_text=by_text or {}, top=top
    )


FAMILIES: dict[str | None, tuple[Family, ...]] = {
    "c": (Family("m1", ("m1", "m2")), Family("m3", ("m3",)))
}
TEXTS = {"m1": "t1", "m2": "t2", "m3": "t3", "m4": "t4"}


def _place(system_one, system_two, *, families=FAMILIES, settings=SETTINGS):
    reading = loop.read_members(
        families,
        TEXTS,
        taxonomy=TAXONOMY,
        system_one=system_one,
        with_examples=True,
        passage_chars=100,
        concurrency=2,
    )["c"]
    return loop.place_cluster(
        "c",
        reading,
        sample=["t1", "t3", "t2"],
        texts=TEXTS,
        taxonomy=TAXONOMY,
        system_one=system_one,
        system_two=system_two,
        settings=settings,
        concurrency=2,
    )


def test_only_representatives_are_asked_and_members_share_their_verdict():
    one = _decider("one", topic="esc", by_text={"t3": "other"})

    reading = loop.read_members(
        FAMILIES,
        TEXTS,
        taxonomy=TAXONOMY,
        system_one=one,
        with_examples=True,
        passage_chars=100,
        concurrency=2,
    )["c"]

    assert sorted(one.states) == ["t1", "t3"]
    assert [(m.message_id, m.topic, m.on_topic) for m in reading.messages] == [
        ("m1", "esc", True),
        ("m2", "esc", True),
        ("m3", "mob", False),
    ]
    assert (reading.calls, reading.input_tokens) == (2, 4)


def test_topic_question_reads_only_the_first_passage_of_a_long_text():
    one = _decider("one", topic="esc")
    texts = {"m1": "First part.\n\nSecond part.", "m3": "short"}

    loop.read_members(
        {"c": (Family("m1", ("m1",)), Family("m3", ("m3",)))},
        texts,
        taxonomy=TAXONOMY,
        system_one=one,
        with_examples=True,
        passage_chars=15,
        concurrency=1,
    )

    assert sorted(one.states) == ["First part.", "short"]


def test_topic_with_lead_above_cutoff_is_placed_without_system_two():
    one, two = _decider("one", topic="esc"), _decider("two")

    placement = _place(one, two)

    assert (placement.outcome, placement.topic, placement.answered_by) == (
        "placed",
        "esc",
        "system_one",
    )
    assert (placement.lead, placement.on_topic_count, two.calls.total()) == (
        1.0,
        2,
        0,
    )
    assert (placement.members_read, placement.families, placement.messages) == (
        3,
        2,
        2,
    )


def test_small_lead_asks_system_two_among_leading_topics_with_on_topic_texts():
    one = _decider("one", top=0.4, topic="esc", by_text={"t3": "other"})
    two = _decider("two", topic="mob", subtopic="law")
    families = {"c": (*FAMILIES["c"], Family("m4", ("m4",)))}

    placement = _place(one, two, families=families)

    assert (placement.outcome, placement.topic, placement.subtopic) == (
        "placed",
        "mob",
        "law",
    )
    assert list(two.asked["topic"].answers) == ["mob", "esc"]
    assert "t3" not in two.states[0]
    assert ("t1" in two.states[0], "t4" in two.states[0]) == (True, True)
    assert (placement.system_one_topic, placement.system_two_topic) == ("esc", "mob")


def test_too_few_on_topic_families_drop_the_cluster_without_system_two():
    one = _decider("one", topic="esc", noise="sports", by_text={"t3": "other"})
    two = _decider("two", topic="esc")

    placement = _place(one, two, families={"c": FAMILIES["c"]})

    assert (placement.outcome, placement.noise_category, placement.topic) == (
        "noise_category",
        "sports",
        None,
    )
    assert (placement.on_topic_count, placement.system_one_topic) == (1, "esc")
    assert two.calls.total() == 0


def test_dropped_cluster_with_none_leading_the_noise_question_is_other():
    one = _decider("one", topic="other", noise="none")

    assert _place(one, _decider("two")).outcome == "other"


def test_system_two_failing_keeps_system_one_topic_as_unsure():
    one, two = _decider("one", top=0.4, topic="esc"), _decider("two")

    placement = _place(one, two)

    assert (placement.outcome, placement.topic, placement.system_two_calls) == (
        "unsure",
        "esc",
        1,
    )


def test_cluster_system_one_answered_none_of_is_unsure_without_system_two():
    one, two = _decider("one"), _decider("two", topic="esc")

    placement = _place(one, two)

    assert (placement.outcome, placement.topic, two.calls.total()) == (
        "unsure",
        None,
        0,
    )


def test_tokens_add_up_over_both_systems():
    one, two = _decider("one", top=0.4, topic="esc"), _decider("two", topic="esc")

    placement = _place(one, two)

    assert (placement.input_tokens, placement.system_two_input_tokens) == (6, 2)


def test_small_lead_without_asking_system_two_is_unsure_with_system_one_topic():
    one = _decider("one", top=0.4, topic="esc")
    two = _decider("two")
    settings = PlacementConfig(messages_per_cluster=2, cutoff=0.5, min_on_topic_texts=2)

    placement = _place(one, two, settings=settings)

    assert (placement.outcome, placement.topic, placement.system_one_topic) == (
        "unsure",
        "esc",
        "esc",
    )
    assert (two.calls.total(), placement.system_two_calls) == (0, 0)


def test_unsure_subtopic_without_asking_system_two_keeps_system_one_subtopic():
    one = _decider("one", top=0.7, topic="mob", subtopic="law")
    two = _decider("two", subtopic="tcc")
    settings = PlacementConfig(messages_per_cluster=2, cutoff=0.5, min_on_topic_texts=2)

    placement = _place(one, two, settings=settings)

    assert (placement.outcome, placement.topic, placement.subtopic) == (
        "unsure",
        "mob",
        "law",
    )
    assert two.calls.total() == 0


def test_system_two_is_required_when_asking_is_on():
    one = _decider("one", topic="esc")

    with pytest.raises(ValueError, match="ask_system_two"):
        _place(one, None)


def test_asking_system_two_and_with_examples_default_to_off():
    settings = PlacementConfig()

    assert (settings.ask_system_two, settings.with_examples) == (False, False)

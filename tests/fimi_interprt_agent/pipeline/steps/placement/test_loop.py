"""Placing asks System 2 only when System 1 is unsure; a drop needs its `other`."""

import threading
from collections import Counter
from collections.abc import Mapping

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
TEXTS = ["m1", "m2", "m3"]


@define
class AnsweringDecider(Decider[DeciderConfig]):
    """Decider that gives, per question name, one answer with probability `top`.

    A question missing from `answers` fails; calls are counted per question name.
    """

    answers: Mapping[str, str] = field(factory=dict)
    top: float = 1.0
    calls: Counter[str] = field(factory=Counter, init=False)
    _lock: threading.Lock = field(factory=threading.Lock, init=False)

    def decide(self, state: str, question: Question) -> Decision:
        with self._lock:
            self.calls[question.name] += 1
        if question.name not in self.answers:
            raise DecisionFailed("no answer scripted")
        answer = self.answers[question.name]
        rest = (1 - self.top) / (len(question.answers) - 1)
        probabilities = {
            name: self.top if name == answer else rest for name in question.answers
        }
        return Decision(answer, probabilities, 0.0, 2, 1, decided_by=self.config.kind)


def _decider(kind: str, top: float = 1.0, **answers: str) -> AnsweringDecider:
    return AnsweringDecider(DeciderConfig(kind=kind), answers=answers, top=top)


def _place(system_one, system_two, *, texts=TEXTS):
    return loop.place_cluster(
        "c",
        texts,
        taxonomy=TAXONOMY,
        system_one=system_one,
        system_two=system_two,
        settings=PlacementConfig(messages_per_cluster=2, cutoff=0.5),
        concurrency=2,
    )


def test_confident_topic_is_placed_without_system_two():
    one, two = _decider("one", topic="esc"), _decider("two")

    placement = _place(one, two)

    assert (placement.outcome, placement.topic, placement.answered_by) == (
        "placed",
        "esc",
        "system_one",
    )
    assert (placement.messages, placement.system_one_calls, two.calls.total()) == (
        2,
        2,
        0,
    )


def test_unsure_system_one_goes_to_system_two_whose_topic_stands():
    one = _decider("one", top=0.4, topic="esc")
    two = _decider("two", topic="mob", subtopic="law")

    placement = _place(one, two)

    assert (placement.outcome, placement.topic, placement.subtopic) == (
        "placed",
        "mob",
        "law",
    )
    assert (placement.system_one_topic, placement.system_two_topic) == ("esc", "mob")
    assert (placement.system_two_calls, placement.answered_by) == (2, "system_two")


def test_confident_other_from_system_one_still_needs_system_two_to_drop():
    one = _decider("one", topic="other", noise="none")
    two = _decider("two", topic="esc")

    placement = _place(one, two)

    assert (placement.outcome, placement.topic, placement.system_two_calls) == (
        "placed",
        "esc",
        1,
    )


def test_drop_confirmed_by_system_two_names_the_noise_category():
    one = _decider("one", topic="other", noise="sports")
    two = _decider("two", topic="other")

    placement = _place(one, two)

    assert (placement.outcome, placement.noise_category, placement.topic) == (
        "noise_category",
        "sports",
        None,
    )


def test_drop_with_none_leading_the_noise_question_is_other():
    one = _decider("one", topic="other", noise="none")
    two = _decider("two", topic="other")

    assert _place(one, two).outcome == "other"


def test_system_two_failing_leaves_the_cluster_unsure():
    one, two = _decider("one", top=0.4, topic="esc"), _decider("two")

    placement = _place(one, two)

    assert (placement.outcome, placement.topic, placement.system_two_calls) == (
        "unsure",
        None,
        1,
    )


def test_cluster_without_texts_is_unsure_and_asks_nobody():
    one, two = _decider("one", topic="esc"), _decider("two")

    placement = _place(one, two, texts=[])

    assert (placement.outcome, one.calls.total(), two.calls.total()) == (
        "unsure",
        0,
        0,
    )


def test_tokens_add_up_over_both_systems():
    one, two = _decider("one", top=0.4, topic="esc"), _decider("two", topic="esc")

    placement = _place(one, two)

    assert (placement.input_tokens, placement.system_two_input_tokens) == (6, 2)

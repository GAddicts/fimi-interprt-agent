"""Asking many pairs keeps their order and turns refusals and failures into statuses."""

import pytest
from attrs import define

from fimi_interprt_agent.pipeline.models.decisions import asking
from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    Decision,
    DecisionFailed,
    DecisionRefused,
    Question,
)
from fimi_interprt_agent.pipeline.models.decisions.questions import states_question


@define
class EchoDecider(Decider[DeciderConfig]):
    """Decider that refuses "refuse", fails on "fail", else answers with the text."""

    def decide(self, state: str, question: Question) -> Decision:
        if state == "refuse":
            raise DecisionRefused("bio")
        if state == "fail":
            raise DecisionFailed("timeout")
        probabilities = {name: float(name == state) for name in question.answers}
        return Decision(state, probabilities, 1.0, input_tokens=2, output_tokens=1)


def test_answers_keep_pair_order_with_refusals_and_failures_as_statuses():
    question = states_question("n")
    texts = ["states", "refuse", "fail", "unrelated"]

    answers = asking.ask_all(
        EchoDecider(DeciderConfig(kind="echo")),
        [(text, question) for text in texts],
        concurrency=3,
    )

    assert [
        (a.status, a.decision and a.decision.answer, a.detail) for a in answers
    ] == [
        ("answered", "states", ""),
        ("refused", None, "bio"),
        ("failed", None, "timeout"),
        ("answered", "unrelated", ""),
    ]


def test_a_batch_refusal_or_failure_becomes_the_status_of_each_of_its_answers():
    question = states_question("n")

    answers = asking.ask_batches(
        EchoDecider(DeciderConfig(kind="echo")),
        [
            ("states", [question, question]),
            ("refuse", [question]),
            ("fail", [question]),
        ],
        concurrency=2,
    )

    assert [[a.status for a in batch] for batch in answers] == [
        ["answered", "answered"],
        ["refused"],
        ["failed"],
    ]
    assert answers[0][1].decision is not None


def test_a_phase_above_the_failed_share_stops_with_its_counts():
    with pytest.raises(asking.DecisionsFailedError, match="3 of 100 System 1"):
        asking.check_failed(3, 100, phase="reading", max_share=0.02)


def test_a_phase_at_the_failed_share_goes_on():
    asking.check_failed(2, 100, phase="reading", max_share=0.02)
    asking.check_failed(0, 0, phase="reading", max_share=0.0)

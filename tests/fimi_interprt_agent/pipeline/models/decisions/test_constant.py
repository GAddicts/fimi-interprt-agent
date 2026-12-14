"""`constant` decider: always its answer; a config error if the question lacks it."""

import pytest

from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.models.decisions.base import DeciderFactory, Question

QUESTION = Question(name="q", instructions="?", answers={"yes": "y", "no": "n"})


def test_constant_decider_gives_its_answer_with_certainty_and_no_tokens():
    decider = DeciderFactory.from_config({"kind": "constant", "answer": "no"})

    decision = decider.decide("text", QUESTION)

    assert (decision.answer, decision.confidence, decision.input_tokens) == ("no", 1, 0)
    assert decision.probabilities == {"yes": 0.0, "no": 1.0}


def test_constant_decider_rejects_answer_the_question_lacks():
    decider = DeciderFactory.from_config({"kind": "constant", "answer": "maybe"})

    with pytest.raises(ConfigError, match="one of: yes, no"):
        decider.decide("text", QUESTION)


def test_constant_decider_answers_a_named_question_with_its_own_answer():
    decider = DeciderFactory.from_config(
        {"kind": "constant", "answer": "maybe", "by_question": {"q": "yes"}}
    )

    assert decider.decide("text", QUESTION).answer == "yes"

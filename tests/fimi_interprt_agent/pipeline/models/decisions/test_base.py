"""Confidence is 0 for a uniform answer and 1 for a certain one."""

import pytest

from fimi_interprt_agent.pipeline.models.decisions.base import Question, confidence_of


def test_confidence_of_uniform_probabilities_is_zero():
    assert confidence_of({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}) == pytest.approx(0.0)


def test_confidence_of_certain_answer_is_one():
    assert confidence_of({"a": 0.0, "b": 1.0}) == 1.0


def test_question_with_one_answer_is_rejected():
    with pytest.raises(ValueError, match="at least two answers"):
        Question(name="q", instructions="?", answers={"only": "the one"})

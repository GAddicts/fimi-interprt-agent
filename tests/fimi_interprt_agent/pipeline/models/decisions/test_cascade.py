"""`cascade` decider: the first answer stands from the cutoff on, else the second's."""

import pytest
from attrs import define, field

from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    DeciderFactory,
    Decision,
    DecisionFailed,
    DecisionRefused,
    Question,
)
from fimi_interprt_agent.pipeline.models.decisions.items.cascade import CascadeDecider

QUESTION = Question(name="q", instructions="?", answers={"yes": "y", "no": "n"})


@define
class FixedDecider(Decider[DeciderConfig]):
    """Decider that gives one answer at one confidence, or raises `error`."""

    answer: str = "yes"
    confidence: float = 1.0
    error: Exception | None = None
    calls: int = field(default=0, init=False)

    def decide(self, state: str, question: Question) -> Decision:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return Decision(
            self.answer,
            {name: float(name == self.answer) for name in question.answers},
            self.confidence,
            input_tokens=1,
            output_tokens=1,
            decided_by=self.config.kind,
        )


def _cascade(first: FixedDecider, second: FixedDecider, cutoff: float = 0.5):
    cascade = DeciderFactory.from_config(
        {
            "kind": "cascade",
            "first": {"kind": "constant", "answer": "yes"},
            "second": {"kind": "constant", "answer": "no"},
            "cutoff": cutoff,
        }
    )
    assert isinstance(cascade, CascadeDecider)
    # Fakes take the place of the kinds the config built.
    cascade._first, cascade._second = first, second
    return cascade


def _fixed(kind: str, **kwargs) -> FixedDecider:
    return FixedDecider(DeciderConfig(kind=kind), **kwargs)


def test_cascade_builds_both_deciders_by_kind_and_records_the_one_that_answered():
    cascade = DeciderFactory.from_config(
        {
            "kind": "cascade",
            "first": {"kind": "constant", "answer": "yes"},
            "second": {"kind": "constant", "answer": "no"},
        }
    )

    decision = cascade.decide("text", QUESTION)

    assert (decision.answer, decision.decided_by) == ("yes", "constant")


def test_first_answer_at_or_above_cutoff_stands_and_second_is_not_asked():
    first, second = _fixed("one", confidence=0.5), _fixed("two", answer="no")

    decision = _cascade(first, second).decide("text", QUESTION)

    assert (decision.answer, decision.decided_by, second.calls) == ("yes", "one", 0)


def test_first_answer_below_cutoff_goes_to_second():
    first, second = _fixed("one", confidence=0.4), _fixed("two", answer="no")

    decision = _cascade(first, second).decide("text", QUESTION)

    assert (decision.answer, decision.decided_by, first.calls) == ("no", "two", 1)


@pytest.mark.parametrize("error", [DecisionFailed("timeout"), DecisionRefused("bio")])
def test_first_failing_or_refusing_goes_to_second(error):
    first, second = _fixed("one", error=error), _fixed("two", answer="no")

    decision = _cascade(first, second).decide("text", QUESTION)

    assert (decision.answer, decision.decided_by) == ("no", "two")


def test_second_failing_propagates():
    first = _fixed("one", confidence=0.0)
    second = _fixed("two", error=DecisionFailed("timeout"))

    with pytest.raises(DecisionFailed, match="timeout"):
        _cascade(first, second).decide("text", QUESTION)

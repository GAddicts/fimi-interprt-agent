"""Decider family: closed questions about one text, their answers and the base."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from attrs import define, field, frozen

from nuikit.registry import Configurable, ConfigurableFactory, KindConfig


def _two_or_more(_: object, __: object, value: Mapping[str, str]) -> None:
    if len(value) < 2:
        raise ValueError(f"a question needs at least two answers, got {len(value)}")


@frozen
class Question:
    """Closed question about a text; `answers` maps each allowed answer to its sense."""

    name: str
    instructions: str
    answers: Mapping[str, str] = field(validator=_two_or_more)


@frozen
class Decision:
    """One answer with a probability per allowed answer and the tokens it cost.

    `decided_by` is the kind of the decider that answered: each kind sets its own,
    and a kind that passes the question on keeps the answering one's.
    """

    answer: str
    probabilities: Mapping[str, float]
    confidence: float
    input_tokens: int
    output_tokens: int
    decided_by: str = ""


class DecisionRefused(Exception):  # noqa: N818 - the caller records it as a status, not an error.
    """Model declined to answer; `category` names why, as the model reports it."""

    def __init__(self, category: str) -> None:
        super().__init__(category)
        self.category = category


class DecisionFailed(Exception):  # noqa: N818 - the caller records it as a status, not an error.
    """No usable answer: a transport error, a bad status or a reply off the question."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def confidence_of(probabilities: Mapping[str, float]) -> float:
    """Return how far the top probability is above uniform: 0 uniform, 1 certain."""
    uniform = 1 / len(probabilities)
    return (max(probabilities.values()) - uniform) / (1 - uniform)


class DeciderConfig(KindConfig):
    """Settings every `decider` kind shares."""


@define
class Decider[C: DeciderConfig](Configurable[C], ABC):
    """Model that answers a closed question about one text."""

    @abstractmethod
    def decide(self, state: str, question: Question) -> Decision:
        """Answer `question` about the text `state`.

        Raises:
            DecisionRefused: The model declined to answer.
            DecisionFailed: No usable answer came back.
        """

    def decide_all(self, state: str, questions: Sequence[Question]) -> list[Decision]:
        """Answer each of `questions` about `state`, in order.

        A kind may ask them all in one call; one question's refusal or failure
        then stands for all of them.

        Raises:
            DecisionRefused: The model declined to answer.
            DecisionFailed: No usable answer came back.
        """
        return [self.decide(state, question) for question in questions]


class DeciderFactory(ConfigurableFactory[Decider[Any]]):
    """Registry of `decider` kinds; `decider=KIND` selects one."""

    config_group = "decider"

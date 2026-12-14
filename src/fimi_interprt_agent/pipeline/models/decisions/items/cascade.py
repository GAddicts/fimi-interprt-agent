"""`cascade` decider: a first decider answers, a second where the first is unsure."""

from collections.abc import Mapping
from typing import Any, override

from attrs import define, field
from pydantic import Field, SerializeAsAny, field_validator

from nuikit.registry import KindConfig

from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    DeciderFactory,
    Decision,
    DecisionFailed,
    DecisionRefused,
    Question,
)


class CascadeDeciderConfig(DeciderConfig):
    """Settings of the `cascade` decider."""

    # SerializeAsAny keeps the kind's own fields in the run's config.yaml.
    first: SerializeAsAny[DeciderConfig]
    second: SerializeAsAny[DeciderConfig]
    cutoff: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="first's confidence (0: uniform, 1: certain) from which it "
        "stands; below it, second answers",
    )

    @field_validator("first", "second", mode="before")
    @classmethod
    def _decider_by_kind(cls, data: Mapping[str, Any] | KindConfig) -> KindConfig:
        return DeciderFactory.validate(data)


@DeciderFactory.register("cascade")  # Outermost: attrs replaces the class below it.
@define
class CascadeDecider(Decider[CascadeDeciderConfig]):
    """Decider that asks `first`, and `second` when first is unsure, refuses or fails.

    A refusal or failure of `second` propagates.
    """

    _first: Decider[Any] = field(init=False)
    _second: Decider[Any] = field(init=False)

    def __attrs_post_init__(self) -> None:
        self._first = DeciderFactory.from_config(self.config.first)
        self._second = DeciderFactory.from_config(self.config.second)

    @override
    def decide(self, state: str, question: Question) -> Decision:
        try:
            decision = self._first.decide(state, question)
        except DecisionRefused, DecisionFailed:
            return self._second.decide(state, question)
        if decision.confidence >= self.config.cutoff:
            return decision
        return self._second.decide(state, question)

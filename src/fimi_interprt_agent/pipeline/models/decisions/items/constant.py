"""`constant` decider: one fixed answer, a free floor for comparisons."""

from attrs import define
from pydantic import Field

from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    DeciderFactory,
    Decision,
    Question,
    confidence_of,
)


class ConstantDeciderConfig(DeciderConfig):
    """Settings of the `constant` decider."""

    answer: str = "states"
    by_question: dict[str, str] = Field(
        default={"kind": "framing"},
        description="the answer to a question of this name; every other question "
        "gets `answer`",
    )


@DeciderFactory.register("constant")  # Outermost: attrs replaces the class below it.
@define
class ConstantDecider(Decider[ConstantDeciderConfig]):
    """Decider that always gives its configured answer, with certainty and no tokens."""

    def decide(self, state: str, question: Question) -> Decision:
        answer = self.config.by_question.get(question.name, self.config.answer)
        if answer not in question.answers:
            allowed = ", ".join(question.answers)
            raise ConfigError(
                f"decider.answer {answer!r} is not an answer of question "
                f"{question.name}; set decider.answer to one of: {allowed}"
            )
        probabilities = {name: float(name == answer) for name in question.answers}
        return Decision(
            answer=answer,
            probabilities=probabilities,
            confidence=confidence_of(probabilities),
            input_tokens=0,
            output_tokens=0,
            decided_by=self.kind,
        )

"""Placement questions, the aggregate of a cluster's answers, and its outcome rules."""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Literal

from attrs import frozen
from pydantic import Field, PositiveInt

from nuikit.config import Schema

from fimi_interprt_agent.pipeline.inputs.taxonomies.schema import Taxonomy, Topic
from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decision,
    Question,
    confidence_of,
)

OTHER = "other"
_NONE = "none"

type Outcome = Literal["placed", "noise_category", "other", "unsure"]
type System = Literal["system_one", "system_two"]

_OUTCOMES: tuple[Outcome, ...] = ("placed", "noise_category", "other", "unsure")


class PlacementConfig(Schema):
    """Settings of placing a cluster."""

    messages_per_cluster: PositiveInt = Field(
        default=12,
        description="from its reading set, else its first members; System 1 reads "
        "each alone, System 2 all at once",
    )
    cutoff: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="System 1's mean confidence (0: uniform, 1: certain) from which "
        "its topic stands; below it, or on other, System 2 is asked",
    )


@frozen
class Aggregate:
    """A cluster's answer from its messages' answers.

    `means` is the mean probability of each answer over the `answered` messages;
    `answer` has the largest; `share` is the share of those messages whose own
    answer it is.
    """

    answer: str
    confidence: float
    share: float
    means: Mapping[str, float]
    answered: int


@frozen
class Placement:
    """Where one cluster goes, who answered last and what it cost.

    `confidence`, `share` and `answered_by` describe the last question asked:
    the subtopic's, else the noise category's, else the topic's. `share` is None
    when System 2 answered it. `system_one_topic` and `system_one_confidence` keep
    System 1's topic aggregate, `system_two_topic` System 2's topic answer.
    """

    cluster_id: str
    outcome: Outcome
    topic: str | None
    subtopic: str | None
    noise_category: str | None
    confidence: float | None
    share: float | None
    answered_by: System | None
    system_one_topic: str | None
    system_one_confidence: float | None
    system_two_topic: str | None
    messages: int
    system_one_calls: int
    system_two_calls: int
    input_tokens: int
    output_tokens: int
    system_two_input_tokens: int
    system_two_output_tokens: int
    elapsed_s: float


@frozen
class Summary:
    """A run's figures: clusters by outcome and by topic, and what the calls cost.

    `system_one_only_share` is the share of clusters placed or dropped with no
    System 2 call; None for a run without clusters.
    """

    clusters: Mapping[str, int]
    topics: Mapping[str, int]
    system_one_only_share: float | None
    system_one_calls: int
    system_two_calls: int
    input_tokens: int
    output_tokens: int
    system_two_input_tokens: int
    system_two_output_tokens: int


def topic_question(taxonomy: Taxonomy) -> Question:
    """Return the question which topic a message belongs to, or `other`."""
    answers = {topic.id: topic.definition for topic in taxonomy.topics}
    other = "the message fits none of the topics above"
    if taxonomy.noise:
        examples = "; ".join(n.definition for n in taxonomy.noise)
        other += f". Examples of what this covers: {examples}"
    answers[OTHER] = other
    return Question(
        name="topic",
        instructions="Which topic does this message belong to?",
        answers=answers,
    )


def noise_question(taxonomy: Taxonomy) -> Question:
    """Return the question which noise category a message belongs to, or `none`."""
    answers = {n.id: n.definition for n in taxonomy.noise}
    answers[_NONE] = "the message belongs to none of the categories above"
    return Question(
        name="noise",
        instructions="Which of these categories of off-topic content does this "
        "message belong to?",
        answers=answers,
    )


def subtopic_question(topic: Topic) -> Question:
    """Return the question which subtopic of `topic` a message belongs to.

    Raises:
        ValueError: The topic has fewer than two subtopics, so there is nothing to ask.
    """
    if len(topic.subtopics) < 2:
        raise ValueError(f"topic {topic.id} has fewer than two subtopics")
    return Question(
        name="subtopic",
        instructions=f'Which subtopic of the topic "{topic.name}" does this message '
        "belong to?",
        answers={s.id: s.definition for s in topic.subtopics},
    )


def join(texts: Sequence[str]) -> str:
    """Return `texts` as one state, each inside its own numbered tag."""
    return "\n\n".join(
        f'<message n="{n}">\n{text}\n</message>' for n, text in enumerate(texts, 1)
    )


def aggregate(decisions: Sequence[Decision], question: Question) -> Aggregate | None:
    """Return the cluster's answer from its messages' decisions; None if none answered.

    Ties go to the answer listed first in the question.
    """
    if not decisions:
        return None
    means = {
        name: sum(d.probabilities[name] for d in decisions) / len(decisions)
        for name in question.answers
    }
    answer = max(means, key=lambda name: means[name])
    votes = Counter(d.answer for d in decisions)
    return Aggregate(
        answer=answer,
        confidence=confidence_of(means),
        share=votes[answer] / len(decisions),
        means=means,
        answered=len(decisions),
    )


def stands(result: Aggregate | None, *, cutoff: float) -> bool:
    """Tell whether System 1's aggregate is a confident topic or subtopic."""
    return result is not None and result.answer != OTHER and result.confidence >= cutoff


def drop(noise: Aggregate | None) -> tuple[Outcome, str | None]:
    """Return the outcome of a cluster System 2 dropped, and its noise category.

    No answer to the noise question, or `none` leading it, leaves `other`.
    """
    if noise is None or noise.answer == _NONE:
        return "other", None
    return "noise_category", noise.answer


def summarise(placements: Sequence[Placement]) -> Summary:
    """Return a run's figures."""
    outcomes = Counter(p.outcome for p in placements)
    topics = Counter(p.topic for p in placements if p.outcome == "placed")
    alone = sum(1 for p in placements if p.system_two_calls == 0 and p.messages)
    return Summary(
        clusters={outcome: outcomes[outcome] for outcome in _OUTCOMES},
        topics={topic: n for topic, n in sorted(topics.items()) if topic is not None},
        system_one_only_share=alone / len(placements) if placements else None,
        system_one_calls=sum(p.system_one_calls for p in placements),
        system_two_calls=sum(p.system_two_calls for p in placements),
        input_tokens=sum(p.input_tokens for p in placements),
        output_tokens=sum(p.output_tokens for p in placements),
        system_two_input_tokens=sum(p.system_two_input_tokens for p in placements),
        system_two_output_tokens=sum(p.system_two_output_tokens for p in placements),
    )

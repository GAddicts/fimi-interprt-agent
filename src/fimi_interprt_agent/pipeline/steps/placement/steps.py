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
# System 2 chooses among this many of System 1's leading topics when the cluster
# is not a drop candidate.
_LEADING_TOPICS = 3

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
        description="System 1's topic stands from this lead (top topic's mean "
        "probability minus the runner-up's, over the topics' summed means), its "
        "subtopic from this confidence (0: uniform, 1: certain); below, System 2 "
        "is asked",
    )
    min_on_topic_share: float = Field(
        default=0.1,
        ge=0,
        le=1,
        description="provisional; a cluster with a smaller share of messages whose "
        "own top answer is a topic is a drop candidate: System 2 is asked whatever "
        "the lead, with other offered, and dropping it takes System 2 answering "
        "other; no other cluster is dropped",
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
class TopicChoice:
    """System 1's topic for a cluster, from its messages' answers to the topic question.

    `topic` has the largest mean probability among the topics, `other` left out;
    `lead` is its mean minus the runner-up topic's, over the topics' summed means.
    `share` is the share of the `answered` messages whose own top answer is
    `topic`, `on_topic_share` the share whose own top answer is any topic.
    `leading` lists the topics by mean, largest first.
    """

    topic: str
    lead: float
    share: float
    on_topic_share: float
    leading: tuple[str, ...]
    answered: int


@frozen
class Placement:
    """Where one cluster goes, who answered last and what it cost.

    `confidence`, `share` and `answered_by` describe the last question asked:
    the subtopic's, else the noise category's, else the topic's, whose confidence
    is System 1's lead. `share` is None when System 2 answered it.
    `system_one_topic`, `lead`, `on_topic_share` and `drop_candidate` keep System
    1's topic choice, None without one; `system_two_topic` is System 2's answer
    to the topic question, None when it was not asked or gave none.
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
    lead: float | None
    on_topic_share: float | None
    drop_candidate: bool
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
    drop_candidates: int
    system_one_calls: int
    system_two_calls: int
    input_tokens: int
    output_tokens: int
    system_two_input_tokens: int
    system_two_output_tokens: int


def _other_answer(taxonomy: Taxonomy, *, fits: str) -> str:
    other = f"{fits} none of the topics above"
    if taxonomy.noise:
        examples = "; ".join(n.definition for n in taxonomy.noise)
        other += f". Examples of what this covers: {examples}"
    return other


def topic_question(taxonomy: Taxonomy) -> Question:
    """Return the question which topic a message belongs to, or `other`."""
    answers = {topic.id: topic.definition for topic in taxonomy.topics}
    answers[OTHER] = _other_answer(taxonomy, fits="the message fits")
    return Question(
        name="topic",
        instructions="Which topic does this message belong to?",
        answers=answers,
    )


def cluster_request(
    texts: Sequence[str],
    taxonomy: Taxonomy,
    *,
    topics: Sequence[str],
    drop_candidate: bool,
) -> tuple[str, Question]:
    """Return System 2's state and question: which topic the cluster's messages carry.

    `topics` are the ids offered, in the taxonomy's order; `other` is offered only
    for a drop candidate.
    """
    answers = {t.id: t.definition for t in taxonomy.topics if t.id in topics}
    if drop_candidate:
        answers[OTHER] = _other_answer(taxonomy, fits="the messages as a whole carry")
    instructions = (
        "The texts above are messages from one cluster of similar messages. Many may "
        "be plain reports that carry no framing. Choose the topic whose framing the "
        "cluster's messages carry, judged over the whole set, not message by message."
    )
    return join(texts), Question(
        name="topic", instructions=instructions, answers=answers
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


def choose_topic(
    decisions: Sequence[Decision], taxonomy: Taxonomy
) -> TopicChoice | None:
    """Return System 1's topic from its answers to the topic question; None if none.

    The lead is 1 for a taxonomy of one topic and 0 when the topics' means sum to
    0. Ties go to the topic listed first in the taxonomy.
    """
    if not decisions:
        return None
    ids = [t.id for t in taxonomy.topics]
    means = {
        i: sum(d.probabilities[i] for d in decisions) / len(decisions) for i in ids
    }
    leading = tuple(sorted(ids, key=lambda i: -means[i]))
    total = sum(means.values())
    if len(ids) == 1:
        lead = 1.0
    elif total == 0:
        lead = 0.0
    else:
        lead = (means[leading[0]] - means[leading[1]]) / total
    tops = [
        max(d.probabilities, key=lambda name: d.probabilities[name]) for d in decisions
    ]
    return TopicChoice(
        topic=leading[0],
        lead=lead,
        share=tops.count(leading[0]) / len(decisions),
        on_topic_share=sum(1 for top in tops if top in means) / len(decisions),
        leading=leading,
        answered=len(decisions),
    )


def is_drop_candidate(choice: TopicChoice, *, min_on_topic_share: float) -> bool:
    """Tell whether so few messages are on a topic that System 2 may drop it."""
    return choice.on_topic_share < min_on_topic_share


def system_two_topics(
    choice: TopicChoice, *, cutoff: float, drop_candidate: bool
) -> tuple[str, ...] | None:
    """Return the topics System 2 chooses among; None when System 1's topic stands.

    A drop candidate is offered every topic; any other cluster below the cutoff,
    System 1's three leading topics.
    """
    if drop_candidate:
        return choice.leading
    if choice.lead >= cutoff:
        return None
    return choice.leading[:_LEADING_TOPICS]


def stands(result: Aggregate | None, *, cutoff: float) -> bool:
    """Tell whether System 1's aggregate is a subtopic at or above the cutoff."""
    return result is not None and result.confidence >= cutoff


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
    alone = sum(
        1 for p in placements if p.system_two_calls == 0 and p.outcome != "unsure"
    )
    return Summary(
        clusters={outcome: outcomes[outcome] for outcome in _OUTCOMES},
        topics={topic: n for topic, n in sorted(topics.items()) if topic is not None},
        system_one_only_share=alone / len(placements) if placements else None,
        drop_candidates=sum(1 for p in placements if p.drop_candidate),
        system_one_calls=sum(p.system_one_calls for p in placements),
        system_two_calls=sum(p.system_two_calls for p in placements),
        input_tokens=sum(p.input_tokens for p in placements),
        output_tokens=sum(p.output_tokens for p in placements),
        system_two_input_tokens=sum(p.system_two_input_tokens for p in placements),
        system_two_output_tokens=sum(p.system_two_output_tokens for p in placements),
    )

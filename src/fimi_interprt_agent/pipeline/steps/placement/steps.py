"""Placement questions, the topics of a cluster's messages, and its outcome rules."""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Literal

from attrs import frozen
from pydantic import Field, PositiveInt

from nuikit.config import Schema

from fimi_interprt_agent.pipeline.inputs.taxonomies.schema import Taxonomy, Topic
from fimi_interprt_agent.pipeline.models.decisions.asking import Answer, Status
from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decision,
    Question,
    confidence_of,
)
from fimi_interprt_agent.pipeline.steps.sampling.families import Family

OTHER = "other"
_NONE = "none"
# System 2 chooses among this many of System 1's leading topics.
_LEADING_TOPICS = 3

type Outcome = Literal["placed", "noise_category", "other", "unsure"]
type System = Literal["system_one", "system_two"]

_OUTCOMES: tuple[Outcome, ...] = ("placed", "noise_category", "other", "unsure")


class PlacementConfig(Schema):
    """Settings of placing a cluster."""

    messages_per_cluster: PositiveInt = Field(
        default=12,
        description="caps the texts the noise and subtopic questions read (the "
        "reading set, else first members; System 1 each alone, System 2 all at "
        "once) and the on-topic family representatives System 2's topic question "
        "reads; System 1's topic question reads every family",
    )
    cutoff: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="System 1's topic stands from this lead (top topic's mean "
        "probability minus the runner-up's, over the topics' summed means), its "
        "subtopic from this confidence (0: uniform, 1: certain); below, see "
        "ask_system_two",
    )
    ask_system_two: bool = Field(
        default=False,
        description="true: System 2 chooses the topic of a cluster whose lead is "
        "below cutoff and the subtopic System 1 is unsure of; false: System 2 is "
        "never called and such a cluster keeps System 1's answer as unsure. "
        "Asking was measured on 91 clusters analysts reviewed: System 2 was asked "
        "about 23, corrected 1 and overturned 4 right topics, and System 1 alone "
        "agreed with the analysts on 76 of 91, against 73",
    )
    min_on_topic_texts: PositiveInt = Field(
        default=5,
        description="provisional; a cluster with fewer duplicate families whose "
        "representative's own top answer is a topic is dropped",
    )
    passage_chars: PositiveInt = Field(
        default=6000,
        description="the topic question reads a text up to the end of its first "
        "passage this long, cut at a paragraph or sentence end",
    )
    with_examples: bool = Field(
        default=False,
        description="true: a topic's answer in the topic questions gives its "
        "examples after its definition; on the measured run examples changed no "
        "result and made the question 2.5 times slower",
    )


@frozen
class MessageTopic:
    """System 1's topic answer for one member, given by its family's representative.

    `cluster_id` is None for a message in no cluster. `status` is the
    representative's; `probabilities` is None unless it was
    answered. `topic` is the topic with the largest probability, `other` left out;
    `on_topic` tells whether the largest answer of all is a topic.
    """

    cluster_id: str | None
    message_id: str
    representative_id: str
    status: Status
    probabilities: Mapping[str, float] | None
    topic: str | None
    on_topic: bool

    @property
    def topic_probability(self) -> float | None:
        """Return the probability of `topic`; None without an answer."""
        if self.probabilities is None or self.topic is None:
            return None
        return self.probabilities[self.topic]

    @property
    def other_probability(self) -> float | None:
        """Return the probability of `other`; None without an answer."""
        return None if self.probabilities is None else self.probabilities[OTHER]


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
    """System 1's topic for a cluster, from the topic answers of all its members.

    `topic` has the largest mean probability among the topics over the `answered`
    members, `other` left out; `lead` is its mean minus the runner-up topic's, over
    the topics' summed means. `share` is the share of those members whose own top
    answer is `topic`, `on_topic_share` the share whose own top answer is any
    topic. `on_topic_count` counts the distinct families whose representative is
    on a topic. `leading` lists the topics by mean, largest first.
    """

    topic: str
    lead: float
    share: float
    on_topic_share: float
    on_topic_count: int
    leading: tuple[str, ...]
    answered: int


@frozen
class Placement:
    """Where one cluster goes, who answered last and what it cost.

    `confidence`, `share` and `answered_by` describe the last question asked:
    the subtopic's, else the noise category's, else the topic's, whose confidence
    is System 1's lead. `share` is None when System 2 answered it.
    `system_one_topic`, `lead`, `on_topic_share` and `on_topic_count` keep System
    1's topic choice, None without one; `system_two_topic` is System 2's answer
    to the topic question, None when it was not asked or gave none. `messages` is
    the number of sampled messages the noise and subtopic questions read;
    `members_read` the members whose family System 1 answered.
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
    on_topic_count: int | None
    system_two_topic: str | None
    members_read: int
    families: int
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
    System 2 call; None for a run without clusters. `on_topic_share` is the share
    of answered member messages that are on a topic, None without one;
    `on_topic_messages` counts those messages per topic. These figures, and
    `members_read` and `families`, are of clusters' members only;
    `unclustered_read` counts the messages in no cluster System 1 answered,
    `unclustered_on_topic` those of them on a topic. `decisions_per_s` is the
    number of families System 1 read, in a cluster or not, per second of reading
    them, None when no time passed.
    """

    clusters: Mapping[str, int]
    topics: Mapping[str, int]
    system_one_only_share: float | None
    on_topic_share: float | None
    on_topic_messages: Mapping[str, int]
    members_read: int
    families: int
    read_elapsed_s: float
    decisions_per_s: float | None
    system_one_calls: int
    system_two_calls: int
    input_tokens: int
    output_tokens: int
    system_two_input_tokens: int
    system_two_output_tokens: int
    unclustered_read: int = 0
    unclustered_on_topic: int = 0


def _other_answer(taxonomy: Taxonomy, *, fits: str) -> str:
    other = f"{fits} none of the topics above"
    if taxonomy.noise:
        examples = "; ".join(n.definition for n in taxonomy.noise)
        other += f". Examples of what this covers: {examples}"
    return other


def _topic_answer(topic: Topic, *, with_examples: bool) -> str:
    if with_examples and topic.examples:
        return f"{topic.definition}\n{topic.examples}"
    return topic.definition


def topic_question(taxonomy: Taxonomy, *, with_examples: bool) -> Question:
    """Return the question which topic a message belongs to, or `other`."""
    answers = {
        topic.id: _topic_answer(topic, with_examples=with_examples)
        for topic in taxonomy.topics
    }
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
    with_examples: bool,
) -> tuple[str, Question]:
    """Return System 2's state and question: which topic the cluster's messages carry.

    `topics` are the ids offered, in the taxonomy's order.
    """
    answers = {
        t.id: _topic_answer(t, with_examples=with_examples)
        for t in taxonomy.topics
        if t.id in topics
    }
    instructions = (
        "The texts above are on-topic messages from one cluster of similar messages. "
        "Choose the topic whose framing the cluster's messages carry, judged over "
        "the whole set, not message by message."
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


def message_topics(
    cluster_id: str | None,
    families: Sequence[Family],
    *,
    answers: Mapping[str, Answer],
    taxonomy: Taxonomy,
) -> tuple[MessageTopic, ...]:
    """Return one row per member, each with its family representative's answer.

    `answers` maps each representative's id to System 1's answer to the topic
    question. Ties go to the topic listed first in the taxonomy, and to a topic
    over `other`.
    """
    ids = [t.id for t in taxonomy.topics]
    rows = []
    for family in families:
        answer = answers[family.representative]
        decision = answer.decision
        topic = None
        on_topic = False
        if decision is not None:
            p = decision.probabilities
            topic = max(ids, key=lambda i: p[i])
            on_topic = p[topic] >= p[OTHER]
        rows.extend(
            MessageTopic(
                cluster_id=cluster_id,
                message_id=member,
                representative_id=family.representative,
                status=answer.status,
                probabilities=None if decision is None else decision.probabilities,
                topic=topic,
                on_topic=on_topic,
            )
            for member in family.members
        )
    return tuple(rows)


def choose_topic(
    messages: Sequence[MessageTopic], taxonomy: Taxonomy
) -> TopicChoice | None:
    """Return System 1's topic from its members' answers; None if none answered.

    The lead is 1 for a taxonomy of one topic and 0 when the topics' means sum to
    0. Ties go to the topic listed first in the taxonomy.
    """
    answered = [m for m in messages if m.probabilities is not None]
    if not answered:
        return None
    ids = [t.id for t in taxonomy.topics]
    means = {
        i: sum(m.probabilities[i] for m in answered if m.probabilities) / len(answered)
        for i in ids
    }
    leading = tuple(sorted(ids, key=lambda i: -means[i]))
    total = sum(means.values())
    if len(ids) == 1:
        lead = 1.0
    elif total == 0:
        lead = 0.0
    else:
        lead = (means[leading[0]] - means[leading[1]]) / total
    on_topic = [m for m in answered if m.on_topic]
    return TopicChoice(
        topic=leading[0],
        lead=lead,
        share=sum(1 for m in on_topic if m.topic == leading[0]) / len(answered),
        on_topic_share=len(on_topic) / len(answered),
        on_topic_count=len({m.representative_id for m in on_topic}),
        leading=leading,
        answered=len(answered),
    )


def is_dropped(choice: TopicChoice, *, min_on_topic_texts: int) -> bool:
    """Tell whether too few distinct texts of the cluster are on a topic to keep it."""
    return choice.on_topic_count < min_on_topic_texts


def system_two_topics(choice: TopicChoice, *, cutoff: float) -> tuple[str, ...] | None:
    """Return System 1's leading topics for System 2; None when its topic stands."""
    if choice.lead >= cutoff:
        return None
    return choice.leading[:_LEADING_TOPICS]


def system_two_messages(
    messages: Sequence[MessageTopic], *, limit: int
) -> tuple[str, ...]:
    """Return up to `limit` on-topic representatives, most surely on a topic first.

    One id per family; a representative is surer the smaller its probability of
    `other`; ties by id.
    """
    on_topic = {
        m.representative_id: m.other_probability or 0.0 for m in messages if m.on_topic
    }
    ranked = sorted(on_topic, key=lambda i: (on_topic[i], i))
    return tuple(ranked[:limit])


def stands(result: Aggregate | None, *, cutoff: float) -> bool:
    """Tell whether System 1's aggregate is a subtopic at or above the cutoff."""
    return result is not None and result.confidence >= cutoff


def drop(noise: Aggregate | None) -> tuple[Outcome, str | None]:
    """Return the outcome of a dropped cluster, and its noise category.

    No answer to the noise question, or `none` leading it, leaves `other`.
    """
    if noise is None or noise.answer == _NONE:
        return "other", None
    return "noise_category", noise.answer


def summarise(
    placements: Sequence[Placement],
    messages: Sequence[MessageTopic],
    *,
    read_elapsed_s: float,
    unclustered: Sequence[MessageTopic] = (),
) -> Summary:
    """Return a run's figures; `read_elapsed_s` is the time System 1 read members.

    `unclustered` holds the answers about messages in no cluster.
    """
    outcomes = Counter(p.outcome for p in placements)
    topics = Counter(p.topic for p in placements if p.outcome == "placed")
    alone = sum(
        1 for p in placements if p.system_two_calls == 0 and p.outcome != "unsure"
    )
    answered = [m for m in messages if m.probabilities is not None]
    on_topic = Counter(m.topic for m in answered if m.on_topic)
    families = sum(p.families for p in placements)
    read = families + len({m.representative_id for m in unclustered})
    return Summary(
        clusters={outcome: outcomes[outcome] for outcome in _OUTCOMES},
        topics={topic: n for topic, n in sorted(topics.items()) if topic is not None},
        system_one_only_share=alone / len(placements) if placements else None,
        on_topic_share=on_topic.total() / len(answered) if answered else None,
        on_topic_messages={
            topic: n for topic, n in sorted(on_topic.items()) if topic is not None
        },
        members_read=len(answered),
        families=families,
        read_elapsed_s=read_elapsed_s,
        decisions_per_s=read / read_elapsed_s if read_elapsed_s > 0 else None,
        system_one_calls=sum(p.system_one_calls for p in placements),
        system_two_calls=sum(p.system_two_calls for p in placements),
        input_tokens=sum(p.input_tokens for p in placements),
        output_tokens=sum(p.output_tokens for p in placements),
        system_two_input_tokens=sum(p.system_two_input_tokens for p in placements),
        system_two_output_tokens=sum(p.system_two_output_tokens for p in placements),
        unclustered_read=sum(m.probabilities is not None for m in unclustered),
        unclustered_on_topic=sum(m.on_topic for m in unclustered),
    )

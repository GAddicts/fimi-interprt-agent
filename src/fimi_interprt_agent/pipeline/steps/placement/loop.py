"""Place clusters: System 1 reads every member's family, System 2 the uncertain ones."""

import time
from collections.abc import Mapping, Sequence
from typing import Any

from attrs import define, field, frozen

from fimi_interprt_agent.pipeline.inputs.taxonomies.schema import Taxonomy
from fimi_interprt_agent.pipeline.models.decisions import asking
from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    Decision,
    Question,
)
from fimi_interprt_agent.pipeline.steps.placement import steps
from fimi_interprt_agent.pipeline.steps.placement.steps import (
    Aggregate,
    MessageTopic,
    Outcome,
    Placement,
    PlacementConfig,
    System,
)
from fimi_interprt_agent.pipeline.steps.sampling import passages
from fimi_interprt_agent.pipeline.steps.sampling.families import Family


@frozen
class Reading:
    """System 1's topic answers for one cluster's members and what they cost.

    `calls` is the number of families asked, one per representative, `failed`
    the number whose call failed.
    """

    messages: tuple[MessageTopic, ...]
    calls: int
    input_tokens: int
    output_tokens: int
    failed: int = 0


def read_members(
    families: Mapping[str | None, Sequence[Family]],
    texts: Mapping[str, str],
    *,
    taxonomy: Taxonomy,
    system_one: Decider[Any],
    with_examples: bool,
    passage_chars: int,
    concurrency: int,
) -> dict[str | None, Reading]:
    """Ask System 1 the topic question about each family representative of each cluster.

    `families` maps a cluster id to its duplicate families, None to the families of
    messages in no cluster; all share one pool of `concurrency` calls. Each text is
    read up to the end of its first passage of at most `passage_chars` characters.
    """
    question = steps.topic_question(taxonomy, with_examples=with_examples)
    pairs = [
        (cid, family.representative)
        for cid, cluster_families in families.items()
        for family in cluster_families
    ]
    answers = asking.ask_all(
        system_one,
        [
            (passages.first(texts[rep], passage_chars=passage_chars), question)
            for _, rep in pairs
        ],
        concurrency=concurrency,
    )
    by_cluster: dict[str | None, dict[str, asking.Answer]] = {
        cid: {} for cid in families
    }
    for (cid, rep), answer in zip(pairs, answers, strict=True):
        by_cluster[cid][rep] = answer
    readings = {}
    for cid, cluster_answers in by_cluster.items():
        decisions = [a.decision for a in cluster_answers.values() if a.decision]
        readings[cid] = Reading(
            messages=steps.message_topics(
                cid, families[cid], answers=cluster_answers, taxonomy=taxonomy
            ),
            calls=len(cluster_answers),
            input_tokens=sum(d.input_tokens for d in decisions),
            output_tokens=sum(d.output_tokens for d in decisions),
            failed=asking.failed_count(list(cluster_answers.values())),
        )
    return readings


def place_cluster(
    cluster_id: str,
    reading: Reading,
    *,
    sample: Sequence[str],
    texts: Mapping[str, str],
    taxonomy: Taxonomy,
    system_one: Decider[Any],
    system_two: Decider[Any] | None,
    settings: PlacementConfig,
    concurrency: int,
) -> Placement:
    """Return where the cluster goes, from System 1's answers about its members.

    `sample` holds the texts the noise and subtopic questions read, at most
    `messages_per_cluster` of them; `texts` maps every message id to its text.
    A cluster whose members System 1 answered none of is `unsure` without System
    2. A cluster with fewer on-topic families than `min_on_topic_texts` is
    dropped. A cluster whose System 2 call refuses or fails keeps System 1's topic
    and is `unsure`. Without `ask_system_two`, `system_two` is never called and a
    cluster below the cutoff, in its topic or its subtopic, is `unsure` with System
    1's answer.

    Raises:
        ValueError: `ask_system_two` is set but `system_two` is None.
    """
    if settings.ask_system_two and system_two is None:
        raise ValueError("ask_system_two is set but there is no System 2 decider")
    run = _Run(
        cluster_id=cluster_id,
        reading=reading,
        sample=sample[: settings.messages_per_cluster],
        system_one=system_one,
        system_two=system_two,
        settings=settings,
        concurrency=concurrency,
        system_one_calls=reading.calls,
        input_tokens=reading.input_tokens,
        output_tokens=reading.output_tokens,
    )
    return run.place(taxonomy, texts)


@define
class _Run:
    """State of placing one cluster: what was asked, what was found, what it cost."""

    cluster_id: str
    reading: Reading
    sample: Sequence[str]
    system_one: Decider[Any]
    system_two: Decider[Any] | None
    settings: PlacementConfig
    concurrency: int
    start_s: float = field(factory=time.perf_counter)
    topic: str | None = None
    subtopic: str | None = None
    noise_category: str | None = None
    confidence: float | None = None
    share: float | None = None
    answered_by: System | None = None
    system_one_topic: str | None = None
    lead: float | None = None
    on_topic_share: float | None = None
    on_topic_count: int | None = None
    system_two_topic: str | None = None
    system_one_calls: int = 0
    system_two_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    system_two_input_tokens: int = 0
    system_two_output_tokens: int = 0

    def place(self, taxonomy: Taxonomy, texts: Mapping[str, str]) -> Placement:
        choice = steps.choose_topic(self.reading.messages, taxonomy)
        if choice is None:
            return self.result("unsure")
        self.system_one_topic = choice.topic
        self.lead, self.on_topic_share = choice.lead, choice.on_topic_share
        self.on_topic_count = choice.on_topic_count
        self.confidence, self.share = choice.lead, choice.share
        self.answered_by = "system_one"
        if steps.is_dropped(
            choice, min_on_topic_texts=self.settings.min_on_topic_texts
        ):
            return self._drop(taxonomy)
        self.topic = choice.topic
        topics = steps.system_two_topics(choice, cutoff=self.settings.cutoff)
        if topics is not None and not self.settings.ask_system_two:
            return self.result("unsure")
        if topics is not None:
            shown = steps.system_two_messages(
                self.reading.messages, limit=self.settings.messages_per_cluster
            )
            state, question = steps.cluster_request(
                [texts[message_id] for message_id in shown],
                taxonomy,
                topics=topics,
                with_examples=self.settings.with_examples,
            )
            second = self._ask_two(state, question)
            if second is None:
                return self.result("unsure")
            self.system_two_topic = self.topic = second.answer
        return self._place_subtopic(taxonomy)

    def _place_subtopic(self, taxonomy: Taxonomy) -> Placement:
        topic = next(t for t in taxonomy.topics if t.id == self.topic)
        if len(topic.subtopics) == 1:
            self.subtopic = topic.subtopics[0].id
        if len(topic.subtopics) < 2:
            return self.result("placed")
        question = steps.subtopic_question(topic)
        first = self._ask_one(question)
        if steps.stands(first, cutoff=self.settings.cutoff):
            self.subtopic = first.answer if first else None
            return self.result("placed")
        if not self.settings.ask_system_two:
            self.subtopic = first.answer if first else None
            return self.result("unsure")
        second = self._ask_two(steps.join(self.sample), question)
        if second is None:
            return self.result("unsure")
        self.subtopic = second.answer
        return self.result("placed")

    def _drop(self, taxonomy: Taxonomy) -> Placement:
        if not taxonomy.noise:
            return self.result("other")
        noise = self._ask_one(steps.noise_question(taxonomy))
        outcome, self.noise_category = steps.drop(noise)
        return self.result(outcome)

    def _ask_one(self, question: Question) -> Aggregate | None:
        """Ask System 1 about each sampled text; return the aggregate of its answers."""
        answers = asking.ask_all(
            self.system_one,
            [(text, question) for text in self.sample],
            concurrency=self.concurrency,
        )
        self.system_one_calls += len(answers)
        decisions = [a.decision for a in answers if a.decision is not None]
        for decision in decisions:
            self._count(decision)
        result = steps.aggregate(decisions, question)
        if result is not None:
            self.confidence, self.share = result.confidence, result.share
            self.answered_by = "system_one"
        return result

    def _ask_two(self, state: str, question: Question) -> Decision | None:
        """Ask System 2 once about `state`; None when it refuses or fails."""
        if self.system_two is None:
            raise ValueError(
                "a question for System 2 came up but there is no System 2 decider"
            )
        (answer,) = asking.ask_all(self.system_two, [(state, question)], concurrency=1)
        self.system_two_calls += 1
        decision = answer.decision
        if decision is None:
            return None
        self._count(decision)
        self.system_two_input_tokens += decision.input_tokens
        self.system_two_output_tokens += decision.output_tokens
        self.confidence, self.share = decision.confidence, None
        self.answered_by = "system_two"
        return decision

    def _count(self, decision: Decision) -> None:
        self.input_tokens += decision.input_tokens
        self.output_tokens += decision.output_tokens

    def result(self, outcome: Outcome) -> Placement:
        return Placement(
            cluster_id=self.cluster_id,
            outcome=outcome,
            topic=self.topic,
            subtopic=self.subtopic,
            noise_category=self.noise_category,
            confidence=self.confidence,
            share=self.share,
            answered_by=self.answered_by,
            system_one_topic=self.system_one_topic,
            lead=self.lead,
            on_topic_share=self.on_topic_share,
            on_topic_count=self.on_topic_count,
            system_two_topic=self.system_two_topic,
            members_read=sum(
                1 for m in self.reading.messages if m.probabilities is not None
            ),
            families=self.reading.calls,
            messages=len(self.sample),
            system_one_calls=self.system_one_calls,
            system_two_calls=self.system_two_calls,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            system_two_input_tokens=self.system_two_input_tokens,
            system_two_output_tokens=self.system_two_output_tokens,
            elapsed_s=time.perf_counter() - self.start_s,
        )

"""Place one cluster: System 1 reads each message, System 2 the uncertain ones."""

import time
from collections.abc import Sequence
from typing import Any

from attrs import define, field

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
    Outcome,
    Placement,
    PlacementConfig,
    System,
)


def place_cluster(
    cluster_id: str,
    texts: Sequence[str],
    *,
    taxonomy: Taxonomy,
    system_one: Decider[Any],
    system_two: Decider[Any],
    settings: PlacementConfig,
    concurrency: int,
) -> Placement:
    """Return where the cluster of `texts` goes.

    `texts` are the messages System 1 reads, at most `messages_per_cluster` of them
    are read; `concurrency` bounds System 1's calls at once. A cluster without
    texts, or whose texts System 1 answered none of, is `unsure` without System 2.
    A cluster whose System 2 call refuses or fails keeps System 1's topic and is
    `unsure`.
    """
    run = _Run(
        cluster_id=cluster_id,
        texts=texts[: settings.messages_per_cluster],
        system_one=system_one,
        system_two=system_two,
        settings=settings,
        concurrency=concurrency,
    )
    if not run.texts:
        return run.result("unsure")
    return run.place(taxonomy)


@define
class _Run:
    """State of placing one cluster: what was asked, what was found, what it cost."""

    cluster_id: str
    texts: Sequence[str]
    system_one: Decider[Any]
    system_two: Decider[Any]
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
    drop_candidate: bool = False
    system_two_topic: str | None = None
    system_one_calls: int = 0
    system_two_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    system_two_input_tokens: int = 0
    system_two_output_tokens: int = 0

    def place(self, taxonomy: Taxonomy) -> Placement:
        choice = steps.choose_topic(
            self._decisions_one(steps.topic_question(taxonomy)), taxonomy
        )
        if choice is None:
            return self.result("unsure")
        self.topic = self.system_one_topic = choice.topic
        self.lead, self.on_topic_share = choice.lead, choice.on_topic_share
        self.confidence, self.share = choice.lead, choice.share
        self.answered_by = "system_one"
        self.drop_candidate = steps.is_drop_candidate(
            choice, min_on_topic_share=self.settings.min_on_topic_share
        )
        topics = steps.system_two_topics(
            choice, cutoff=self.settings.cutoff, drop_candidate=self.drop_candidate
        )
        if topics is not None:
            state, question = steps.cluster_request(
                self.texts,
                taxonomy,
                topics=topics,
                drop_candidate=self.drop_candidate,
            )
            second = self._ask_two(state, question)
            if second is None:
                return self.result("unsure")
            self.system_two_topic = second.answer
            if second.answer == steps.OTHER:
                self.topic = None
                return self._drop(taxonomy)
            self.topic = second.answer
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
        second = self._ask_two(steps.join(self.texts), question)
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

    def _decisions_one(self, question: Question) -> list[Decision]:
        """Ask System 1 about each text; return the answers it gave."""
        answers = asking.ask_all(
            self.system_one,
            [(text, question) for text in self.texts],
            concurrency=self.concurrency,
        )
        self.system_one_calls += len(answers)
        decisions = [a.decision for a in answers if a.decision is not None]
        for decision in decisions:
            self._count(decision)
        return decisions

    def _ask_one(self, question: Question) -> Aggregate | None:
        """Ask System 1 about each text; return the aggregate of its answers."""
        result = steps.aggregate(self._decisions_one(question), question)
        if result is not None:
            self.confidence, self.share = result.confidence, result.share
            self.answered_by = "system_one"
        return result

    def _ask_two(self, state: str, question: Question) -> Decision | None:
        """Ask System 2 once about `state`; None when it refuses or fails."""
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
            drop_candidate=self.drop_candidate,
            system_two_topic=self.system_two_topic,
            messages=len(self.texts),
            system_one_calls=self.system_one_calls,
            system_two_calls=self.system_two_calls,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            system_two_input_tokens=self.system_two_input_tokens,
            system_two_output_tokens=self.system_two_output_tokens,
            elapsed_s=time.perf_counter() - self.start_s,
        )

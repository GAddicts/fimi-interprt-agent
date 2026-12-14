"""Gather evidence: System 1 picks and reads the sentences stating a narrative."""

from collections.abc import Mapping, Sequence
from typing import Any

from attrs import define

from fimi_interprt_agent.pipeline.models.decisions import asking
from fimi_interprt_agent.pipeline.models.decisions.asking import Answer
from fimi_interprt_agent.pipeline.models.decisions.base import Decider, Question
from fimi_interprt_agent.pipeline.models.decisions.questions import states_question
from fimi_interprt_agent.pipeline.steps.evidence import steps
from fimi_interprt_agent.pipeline.steps.evidence.steps import (
    Evidence,
    EvidenceConfig,
    Narrative,
    Scored,
    Sentence,
    Supporter,
)
from fimi_interprt_agent.pipeline.steps.support.steps import MessageInfo

# A sentence to ask about alone: the narrative's position, the message and where.
type _Item = tuple[int, str, Sentence]


@define
class _Cost:
    """What one narrative's questions cost so far."""

    calls: int = 0
    decisions: int = 0
    unanswered: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, answer: Answer) -> None:
        self.decisions += 1
        if answer.decision is None:
            self.unanswered += 1
        else:
            self.input_tokens += answer.decision.input_tokens
            self.output_tokens += answer.decision.output_tokens


def gather(
    narratives: Sequence[Narrative],
    supporters: Mapping[str, Sequence[Supporter]],
    texts: Mapping[str, str],
    info: Mapping[str, MessageInfo],
    *,
    decider: Decider[Any],
    settings: EvidenceConfig,
    narratives_per_request: int,
    keep: int,
    concurrency: int,
) -> list[Evidence]:
    """Return the evidence of each narrative, in order, keeping up to `keep` quotes.

    `supporters` maps a narrative id to the families that state it. With method
    `pick`, System 1 first picks the likeliest sentence of each group of a text's
    sentences; with `every`, every sentence is a candidate. Each candidate is then
    asked about alone: one call per sentence asks up to `narratives_per_request`
    narratives that may quote it. Calls share one pool of `concurrency`.
    """
    chosen = {
        n.id: steps.pick_texts(supporters.get(n.id, ()), info, settings=settings)
        for n in narratives
    }
    found: list[tuple[int, str, list[Sentence]]] = [
        (
            position,
            s.representative_id,
            steps.candidates(s, texts[s.representative_id], settings=settings),
        )
        for position, n in enumerate(narratives)
        for s in chosen[n.id]
    ]
    costs = [_Cost() for _ in narratives]
    if settings.method == "every":
        items = [
            (p, m, sentence) for p, m, sentences in found for sentence in sentences
        ]
    else:
        items = _picks(
            found,
            narratives,
            texts,
            costs=costs,
            decider=decider,
            settings=settings,
            concurrency=concurrency,
        )
    scored = _verify(
        items,
        narratives,
        texts,
        costs=costs,
        decider=decider,
        narratives_per_request=narratives_per_request,
        concurrency=concurrency,
    )
    evidence = []
    for position, n in enumerate(narratives):
        families = supporters.get(n.id, ())
        quotes = steps.pick_quotes(
            scored[position], texts, info, settings=settings, keep=keep
        )
        reported = min(len(quotes), settings.quotes_per_narrative)
        status = steps.status_of(len(families), reported, settings=settings)
        cost = costs[position]
        evidence.append(
            Evidence(
                narrative_id=n.id,
                status=status,
                quotes=tuple(quotes),
                reported=reported,
                families=len(families),
                texts_read=len(chosen[n.id]),
                sentences=len(scored[position]),
                sources=(
                    steps.sources_of(families, info)
                    if status == "single_text"
                    else None
                ),
                calls=cost.calls,
                decisions=cost.decisions,
                decisions_unanswered=cost.unanswered,
                input_tokens=cost.input_tokens,
                output_tokens=cost.output_tokens,
            )
        )
    return evidence


def _picks(
    found: Sequence[tuple[int, str, list[Sentence]]],
    narratives: Sequence[Narrative],
    texts: Mapping[str, str],
    *,
    costs: Sequence[_Cost],
    decider: Decider[Any],
    settings: EvidenceConfig,
    concurrency: int,
) -> list[_Item]:
    """Return the sentence System 1 picks in each group of each text's sentences.

    The state of a pick is the narrative sentence; a group of one sentence needs
    no pick, and a pick that fails gives no sentence.
    """
    items: list[_Item] = []
    asked: list[tuple[int, str, list[Sentence]]] = []
    for position, message_id, sentences in found:
        for group in steps.groups(sentences, size=settings.sentences_per_question):
            if len(group) == 1:
                items.append((position, message_id, group[0]))
            else:
                asked.append((position, message_id, group))
    batches: list[tuple[str, Sequence[Question]]] = [
        (
            narratives[position].sentence,
            [steps.pick_question([texts[message_id][s.start : s.end] for s in group])],
        )
        for position, message_id, group in asked
    ]
    replies = asking.ask_batches(decider, batches, concurrency=concurrency)
    for (position, message_id, group), (answer,) in zip(asked, replies, strict=True):
        costs[position].calls += 1
        costs[position].add(answer)
        if answer.decision is not None:
            items.append((position, message_id, steps.picked(answer.decision, group)))
    return items


def _verify(
    items: Sequence[_Item],
    narratives: Sequence[Narrative],
    texts: Mapping[str, str],
    *,
    costs: Sequence[_Cost],
    decider: Decider[Any],
    narratives_per_request: int,
    concurrency: int,
) -> list[list[Scored]]:
    """Return, per narrative, its candidate sentences scored read alone.

    A sentence several narratives may quote is one call for up to
    `narratives_per_request` of them.
    """
    by_sentence: dict[tuple[str, Sentence], list[int]] = {}
    for i, (_, message_id, sentence) in enumerate(items):
        by_sentence.setdefault((message_id, sentence), []).append(i)
    calls: list[tuple[str, Sentence, list[int]]] = [
        (message_id, sentence, group[j : j + narratives_per_request])
        for (message_id, sentence), group in by_sentence.items()
        for j in range(0, len(group), narratives_per_request)
    ]
    batches: list[tuple[str, Sequence[Question]]] = [
        (
            texts[message_id][sentence.start : sentence.end],
            [states_question(narratives[items[i][0]].sentence) for i in chunk],
        )
        for message_id, sentence, chunk in calls
    ]
    replies = asking.ask_batches(decider, batches, concurrency=concurrency)
    scored: list[list[Scored]] = [[] for _ in narratives]
    for (message_id, sentence, chunk), answers in zip(calls, replies, strict=True):
        costs[items[chunk[0]][0]].calls += 1
        for i, answer in zip(chunk, answers, strict=True):
            position = items[i][0]
            costs[position].add(answer)
            decision = answer.decision
            scored[position].append(
                Scored(
                    narrative_id=narratives[position].id,
                    message_id=message_id,
                    sentence=sentence,
                    states=(
                        None if decision is None else decision.probabilities["states"]
                    ),
                )
            )
    return scored

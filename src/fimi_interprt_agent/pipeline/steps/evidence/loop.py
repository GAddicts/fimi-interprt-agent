"""Gather evidence: System 1 reads each sentence of the passages stating a narrative."""

from collections.abc import Mapping, Sequence
from typing import Any

from fimi_interprt_agent.pipeline.models.decisions import asking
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

    `supporters` maps a narrative id to the families that state it. A sentence
    that several narratives may quote is one call asking up to
    `narratives_per_request` of them at once; calls share one pool of
    `concurrency`.
    """
    picked = {
        n.id: steps.pick_texts(supporters.get(n.id, ()), info, settings=settings)
        for n in narratives
    }
    items: list[tuple[int, str, Sentence]] = [
        (position, s.representative_id, sentence)
        for position, n in enumerate(narratives)
        for s in picked[n.id]
        for sentence in steps.candidates(
            s, texts[s.representative_id], settings=settings
        )
    ]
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
    cost = [[0, 0, 0, 0] for _ in narratives]
    for (message_id, sentence, chunk), answers in zip(calls, replies, strict=True):
        for i, answer in zip(chunk, answers, strict=True):
            position = items[i][0]
            decision = answer.decision
            scored[position].append(
                Scored(
                    narrative_id=narratives[position].id,
                    message_id=message_id,
                    sentence=sentence,
                    states=None
                    if decision is None
                    else decision.probabilities["states"],
                )
            )
            cost[position][0] += 1
            if decision is None:
                cost[position][1] += 1
            else:
                cost[position][2] += decision.input_tokens
                cost[position][3] += decision.output_tokens
    found = []
    for position, n in enumerate(narratives):
        families = supporters.get(n.id, ())
        quotes = steps.pick_quotes(
            scored[position], texts, info, settings=settings, keep=keep
        )
        reported = min(len(quotes), settings.quotes_per_narrative)
        status = steps.status_of(len(families), reported, settings=settings)
        decisions, unanswered, tokens_in, tokens_out = cost[position]
        found.append(
            Evidence(
                narrative_id=n.id,
                status=status,
                quotes=tuple(quotes),
                reported=reported,
                families=len(families),
                texts_read=len(picked[n.id]),
                sentences=len(scored[position]),
                sources=(
                    steps.sources_of(families, info)
                    if status == "single_text"
                    else None
                ),
                decisions=decisions,
                decisions_unanswered=unanswered,
                input_tokens=tokens_in,
                output_tokens=tokens_out,
            )
        )
    return found

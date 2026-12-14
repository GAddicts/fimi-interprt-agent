"""Assign texts to candidate narratives: System 1 reads every passage of every text."""

from collections.abc import Mapping, Sequence
from typing import Any

from fimi_interprt_agent.pipeline.models.decisions import asking
from fimi_interprt_agent.pipeline.models.decisions.asking import Answer
from fimi_interprt_agent.pipeline.models.decisions.base import Decider, Question
from fimi_interprt_agent.pipeline.models.decisions.questions import states_question
from fimi_interprt_agent.pipeline.steps.sampling import passages
from fimi_interprt_agent.pipeline.steps.sampling.passages import Passage
from fimi_interprt_agent.pipeline.steps.support import steps
from fimi_interprt_agent.pipeline.steps.support.steps import (
    AssignConfig,
    Assignment,
    Candidate,
    Unit,
)


def assign(
    candidates: Sequence[Candidate],
    units: Sequence[Unit],
    texts: Mapping[str, str],
    *,
    decider: Decider[Any],
    settings: AssignConfig,
    concurrency: int,
) -> list[Assignment]:
    """Return the verdict of every unit on every candidate, by candidate then unit.

    `texts` maps each representative to its text. Each passage of a text is one
    call that asks up to `narratives_per_request` candidates at once; calls share
    one pool of `concurrency`.
    """
    if not candidates or not units:
        return []
    split = {
        u.representative_id: passages.split(
            texts[u.representative_id], passage_chars=settings.passage_chars
        )
        for u in units
    }
    questions = [states_question(c.sentence) for c in candidates]
    size = settings.narratives_per_request
    chunks = [
        range(i, min(i + size, len(candidates)))
        for i in range(0, len(candidates), size)
    ]
    calls: list[tuple[str, Passage, range]] = [
        (u.representative_id, passage, chunk)
        for u in units
        for passage in split[u.representative_id]
        for chunk in chunks
    ]
    batches: list[tuple[str, Sequence[Question]]] = [
        (texts[rep][p.start : p.end], [questions[i] for i in chunk])
        for rep, p, chunk in calls
    ]
    replies = asking.ask_batches(decider, batches, concurrency=concurrency)
    found: dict[tuple[int, str], list[tuple[Passage, Answer]]] = {}
    for (rep, passage, chunk), answers in zip(calls, replies, strict=True):
        for i, answer in zip(chunk, answers, strict=True):
            found.setdefault((i, rep), []).append((passage, answer))
    return [
        steps.assignment_of(
            candidate.id,
            u.representative_id,
            found[(i, u.representative_id)],
            settings=settings,
        )
        for i, candidate in enumerate(candidates)
        for u in units
    ]

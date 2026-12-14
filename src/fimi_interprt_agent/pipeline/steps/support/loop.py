"""Assign texts to narratives with System 1; confirm its positives with System 2."""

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
    Confirmation,
    Pair,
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
    return assign_groups(
        [(candidates, units)],
        texts,
        decider=decider,
        settings=settings,
        concurrency=concurrency,
    )


def assign_groups(
    groups: Sequence[tuple[Sequence[Candidate], Sequence[Unit]]],
    texts: Mapping[str, str],
    *,
    decider: Decider[Any],
    settings: AssignConfig,
    concurrency: int,
) -> list[Assignment]:
    """Return, group by group, the verdict of each group's units on its candidates.

    Within a group the order is by candidate, then unit. The calls of all groups
    share one pool of `concurrency`, as in `assign`.
    """
    size = settings.narratives_per_request
    split: dict[str, Sequence[Passage]] = {}
    calls: list[tuple[int, str, Passage, range]] = []
    for g, (candidates, units) in enumerate(groups):
        chunks = [
            range(i, min(i + size, len(candidates)))
            for i in range(0, len(candidates), size)
        ]
        for u in units:
            rep = u.representative_id
            if rep not in split:
                split[rep] = passages.split(
                    texts[rep], passage_chars=settings.passage_chars
                )
            calls.extend((g, rep, p, chunk) for p in split[rep] for chunk in chunks)
    questions = [[states_question(c.sentence) for c in cs] for cs, _ in groups]
    batches: list[tuple[str, Sequence[Question]]] = [
        (texts[rep][p.start : p.end], [questions[g][i] for i in chunk])
        for g, rep, p, chunk in calls
    ]
    replies = asking.ask_batches(decider, batches, concurrency=concurrency)
    found: dict[tuple[int, int, str], list[tuple[Passage, Answer]]] = {}
    for (g, rep, passage, chunk), answers in zip(calls, replies, strict=True):
        for i, answer in zip(chunk, answers, strict=True):
            found.setdefault((g, i, rep), []).append((passage, answer))
    return [
        steps.assignment_of(
            candidate.id,
            u.representative_id,
            found[(g, i, u.representative_id)],
            settings=settings,
        )
        for g, (candidates, units) in enumerate(groups)
        for i, candidate in enumerate(candidates)
        for u in units
    ]


def confirm(
    pairs: Sequence[Pair],
    texts: Mapping[str, str],
    *,
    decider: Decider[Any],
    concurrency: int,
) -> list[Confirmation]:
    """Return System 2's verdict on each pair, in order, one call per pair.

    It reads the passage System 1's verdict stands on and answers the same
    question; a refused or failed call leaves the pair without a verdict.
    """
    answers = asking.ask_all(
        decider,
        [
            (
                texts[p.representative_id][p.passage.start : p.passage.end],
                states_question(p.sentence),
            )
            for p in pairs
        ],
        concurrency=concurrency,
    )
    return [steps.confirmation_of(p, a) for p, a in zip(pairs, answers, strict=True)]

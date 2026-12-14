"""Verdicts: what one decider said about one item, or why it said nothing."""

from collections.abc import Mapping
from typing import Literal

from attrs import frozen

from fimi_interprt_agent.evaluation.comparison.questions import Item, Origin
from fimi_interprt_agent.pipeline.models.decisions.base import Decision

type Status = Literal["answered", "refused", "failed"]


@frozen
class Verdict:
    """One item's outcome; `detail` holds the refusal category or failure reason.

    `decided_by` is the kind that answered; empty when none did, and in verdicts
    written before it was recorded.
    """

    item_id: str
    cluster_id: str
    message_id: str
    origin: Origin
    status: Status
    answer: str
    confidence: float | None
    probabilities: Mapping[str, float]
    input_tokens: int
    output_tokens: int
    elapsed_s: float
    detail: str
    decided_by: str = ""


def answered(item: Item, decision: Decision, *, elapsed_s: float) -> Verdict:
    return Verdict(
        item_id=item.id,
        cluster_id=item.cluster_id,
        message_id=item.message_id,
        origin=item.origin,
        status="answered",
        answer=decision.answer,
        confidence=decision.confidence,
        probabilities=decision.probabilities,
        input_tokens=decision.input_tokens,
        output_tokens=decision.output_tokens,
        elapsed_s=elapsed_s,
        detail="",
        decided_by=decision.decided_by,
    )


def unanswered(
    item: Item,
    *,
    status: Literal["refused", "failed"],
    detail: str,
    elapsed_s: float,
) -> Verdict:
    return Verdict(
        item_id=item.id,
        cluster_id=item.cluster_id,
        message_id=item.message_id,
        origin=item.origin,
        status=status,
        answer="",
        confidence=None,
        probabilities={},
        input_tokens=0,
        output_tokens=0,
        elapsed_s=elapsed_s,
        detail=detail,
    )

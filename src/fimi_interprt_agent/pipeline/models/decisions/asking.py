"""Ask one decider many questions at once; refusals and failures become statuses."""

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from attrs import frozen

from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    Decision,
    DecisionFailed,
    DecisionRefused,
    Question,
)

type Status = Literal["answered", "refused", "failed"]


@frozen
class Answer:
    """Outcome of one question; `detail` holds the refusal category or failure reason.

    `decision` is set exactly when `status` is `answered`.
    """

    status: Status
    decision: Decision | None
    detail: str
    elapsed_s: float


def ask_all(
    decider: Decider[Any],
    pairs: Sequence[tuple[str, Question]],
    *,
    concurrency: int,
) -> list[Answer]:
    """Ask `decider` each (text, question) pair on `concurrency` threads, in order."""

    def one(pair: tuple[str, Question]) -> Answer:
        state, question = pair
        start = time.perf_counter()
        try:
            decision = decider.decide(state, question)
        except DecisionRefused as err:
            return Answer("refused", None, err.category, time.perf_counter() - start)
        except DecisionFailed as err:
            return Answer("failed", None, err.reason, time.perf_counter() - start)
        return Answer("answered", decision, "", time.perf_counter() - start)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one, pairs))

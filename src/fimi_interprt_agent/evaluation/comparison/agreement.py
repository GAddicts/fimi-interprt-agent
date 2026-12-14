"""One run's verdict summary and two runs' agreement, computed without side effects."""

import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

from attrs import frozen

from fimi_interprt_agent.evaluation.comparison.verdicts import Verdict


@frozen
class Summary:
    """One run's verdicts: outcomes, answer shares by origin, confidence, time, tokens.

    `mean_confidence` and `median_elapsed_s` are None when no verdict has one.
    """

    answered: int
    refused: int
    failed: int
    member_answer_shares: Mapping[str, float]
    outside_answer_shares: Mapping[str, float]
    mean_confidence: float | None
    median_elapsed_s: float | None
    input_tokens: int
    output_tokens: int


@frozen
class Comparison:
    """Agreement over the items two runs both answered; `pairs[mine][theirs]` counts.

    `same_answer_share` is None when no item is shared, and `kappa` also when the
    chance agreement is 1, as when both runs give one same answer throughout.
    """

    shared: int
    same_answer_share: float | None
    kappa: float | None
    pairs: Mapping[str, Mapping[str, int]]


def summarize(verdicts: Sequence[Verdict]) -> Summary:
    statuses = Counter(verdict.status for verdict in verdicts)
    answered = [verdict for verdict in verdicts if verdict.status == "answered"]
    confidences = [v.confidence for v in answered if v.confidence is not None]
    return Summary(
        answered=statuses["answered"],
        refused=statuses["refused"],
        failed=statuses["failed"],
        member_answer_shares=_shares(
            v.answer for v in answered if v.origin == "member"
        ),
        outside_answer_shares=_shares(
            v.answer for v in answered if v.origin == "outside"
        ),
        mean_confidence=statistics.fmean(confidences) if confidences else None,
        median_elapsed_s=(
            statistics.median(v.elapsed_s for v in verdicts) if verdicts else None
        ),
        input_tokens=sum(verdict.input_tokens for verdict in verdicts),
        output_tokens=sum(verdict.output_tokens for verdict in verdicts),
    )


def compare(mine: Sequence[Verdict], theirs: Sequence[Verdict]) -> Comparison:
    """Return how often two runs give the same answer to the items both answered."""
    their_answers = {v.item_id: v.answer for v in theirs if v.status == "answered"}
    pairs_list = [
        (v.answer, their_answers[v.item_id])
        for v in mine
        if v.status == "answered" and v.item_id in their_answers
    ]
    pairs: dict[str, dict[str, int]] = {}
    for left, right in pairs_list:
        pairs.setdefault(left, {}).setdefault(right, 0)
        pairs[left][right] += 1
    n = len(pairs_list)
    if n == 0:
        return Comparison(shared=0, same_answer_share=None, kappa=None, pairs={})
    observed = sum(left == right for left, right in pairs_list) / n
    left_counts = Counter(left for left, _ in pairs_list)
    right_counts = Counter(right for _, right in pairs_list)
    chance = sum(left_counts[a] * right_counts[a] for a in left_counts) / n**2
    kappa = None if chance == 1 else (observed - chance) / (1 - chance)
    return Comparison(shared=n, same_answer_share=observed, kappa=kappa, pairs=pairs)


def _shares(answers: Iterable[str]) -> dict[str, float]:
    counts = Counter(answers)
    total = sum(counts.values())
    return {answer: count / total for answer, count in sorted(counts.items())}

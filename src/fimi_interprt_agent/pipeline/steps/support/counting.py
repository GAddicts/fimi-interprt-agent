"""Counting a narrative's chunks: shortlist by similarity, tail sample and estimates.

System 1 reads a narrative's own clusters' chunks and the most similar chunks of its
topics exactly; when it still finds enough near the end of that depth, a random
sample of the chunks beyond estimates how many more state the narrative.
"""

import math
from collections.abc import Collection, Mapping, Sequence
from typing import Self

import numpy as np
from attrs import evolve, frozen
from numpy.typing import NDArray
from pydantic import Field, PositiveInt, model_validator

from nuikit.config import Schema
from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.steps.support.steps import (
    Judgement,
    SupportConfig,
    Verdict,
)

# The normal quantile of a two-sided 95% interval.
_Z_95 = 1.959963984540054


class CountConfig(Schema):
    """How the chunks that state a narrative are counted."""

    exact_depth: PositiveInt = Field(
        default=1500,
        description="System 1 reads this many chunks of a narrative's topics, the "
        "most similar to its sentence, and every chunk of its own clusters",
    )
    tail_window: PositiveInt = Field(
        default=250,
        description="the last ranks of exact_depth whose share of chunks System 1 "
        "says state decides whether the rest is sampled",
    )
    min_tail_share: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description="from this share in tail_window, a random sample of the chunks "
        "beyond exact_depth estimates how many state it",
    )
    tail_sample: PositiveInt = Field(default=1000, description="chunks in that sample")

    @model_validator(mode="after")
    def _window_within_depth(self) -> Self:
        if self.tail_window > self.exact_depth:
            raise ValueError(
                f"tail_window {self.tail_window} is above exact_depth "
                f"{self.exact_depth}; lower chunk_naming.tail_window or raise "
                "chunk_naming.exact_depth"
            )
        return self


def topic_pools(
    ids: Sequence[str], parents: Mapping[str, str], topics: Mapping[str, str | None]
) -> dict[str, NDArray[np.intp]]:
    """Return, per topic, the rows of the chunks whose message is on it, in order.

    `ids` are the chunk index's ids by row, `parents` maps each chunk to its
    message and `topics` each message to its topic, None or missing for none.
    """
    found: dict[str, list[int]] = {}
    for row, chunk in enumerate(ids):
        topic = topics.get(parents[chunk])
        if topic is not None:
            found.setdefault(topic, []).append(row)
    return {t: np.array(rows, dtype=np.intp) for t, rows in found.items()}


def pool_of(
    pools: Mapping[str, NDArray[np.intp]], topics: Collection[str]
) -> NDArray[np.intp]:
    """Return the sorted rows of the chunks on any of `topics`, each once."""
    parts = [pools[t] for t in sorted(topics) if t in pools]
    return np.unique(np.concatenate(parts)) if parts else np.empty(0, np.intp)


@frozen(eq=False)
class Shortlist:
    """The chunks System 1 reads exactly for one narrative and those beyond.

    Chunks are rows of the chunk index. `exact` holds the first `exact_depth` of
    the narrative's pool by similarity, then its own clusters' chunks not among
    them; `ranks` gives each its rank in the pool from 0, an own-cluster chunk
    outside the pool none. `tail` holds the rest of the pool outside its own
    clusters, by rank, and `tail_ranks` their ranks; `window` the chunks of the
    last `tail_window` ranks of the depth, empty when the pool is no deeper.
    `tail_size` counts the tail, and stays when `slim` drops it.
    """

    exact: tuple[int, ...]
    ranks: Mapping[int, int]
    window: tuple[int, ...]
    tail: NDArray[np.intp]
    tail_ranks: NDArray[np.intp]
    tail_size: int

    def slim(self) -> Shortlist:
        """Return this shortlist without its tail's rows, which a large pool fills."""
        empty = np.empty(0, dtype=np.intp)
        return evolve(self, tail=empty, tail_ranks=empty)


def shortlist(
    pool: NDArray[np.integer],
    scores: NDArray[np.floating],
    own: Collection[int],
    *,
    settings: CountConfig,
) -> Shortlist:
    """Return the exact set and the tail of a narrative's `pool` of chunk rows.

    `scores` are the pool's cosine similarities to the narrative's sentence, in
    the order of `pool`; ties keep that order. `own` holds the rows of its own
    clusters' chunks, read whatever their rank.
    """
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranked = np.asarray(pool, dtype=np.intp)[order]
    depth = settings.exact_depth
    own_rows = np.array(sorted(own), dtype=np.intp)
    in_own = np.isin(ranked, own_rows)
    top = ranked[:depth].tolist()
    ranks = {row: rank for rank, row in enumerate(top)}
    ranks |= {int(ranked[i]): int(i) for i in np.flatnonzero(in_own)}
    outside = np.flatnonzero(~in_own[depth:]) + depth
    window = ranked[max(depth - settings.tail_window, 0) : depth]
    return Shortlist(
        exact=tuple(dict.fromkeys([*top, *own_rows.tolist()])),
        ranks=ranks,
        window=tuple(window.tolist()) if len(ranked) > depth else (),
        tail=ranked[outside],
        tail_ranks=outside,
        tail_size=len(outside),
    )


def samples_tail(
    found: Shortlist, stating: Collection[int], *, settings: CountConfig
) -> bool:
    """Tell whether the chunks beyond the depth are sampled.

    They are when the tail is not empty and at least `min_tail_share` of the
    window's chunks are in `stating`, the rows System 1 says state the
    narrative. A pool no deeper than `exact_depth` has no window and no tail.
    """
    if not found.tail_size or not found.window:
        return False
    hits = sum(c in stating for c in found.window)
    return hits / len(found.window) >= settings.min_tail_share


def draw_tail(
    found: Shortlist, *, settings: CountConfig, rng: np.random.Generator
) -> list[tuple[int, int]]:
    """Return `tail_sample` chunks of the tail drawn without replacement.

    Each as its row and rank, by rank; the whole tail when it is no larger, and
    nothing is drawn from `rng` then.
    """
    picked = np.arange(len(found.tail))
    if len(found.tail) > settings.tail_sample:
        picked = np.sort(
            rng.choice(len(found.tail), size=settings.tail_sample, replace=False)
        )
    return [(int(found.tail[i]), int(found.tail_ranks[i])) for i in picked.tolist()]


def wilson(successes: int, trials: int) -> tuple[float, float]:
    """Return the 95% Wilson score interval of a share of `successes` in `trials`.

    Raises:
        ValueError: `trials` is not positive or `successes` lies outside it.
    """
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError(f"{successes} successes of {trials} trials have no interval")
    share = successes / trials
    z2 = _Z_95**2
    centre = (share + z2 / (2 * trials)) / (1 + z2 / trials)
    half = (
        _Z_95
        * math.sqrt(share * (1 - share) / trials + z2 / (4 * trials**2))
        / (1 + z2 / trials)
    )
    return max(0.0, centre - half), min(1.0, centre + half)


@frozen
class Estimate:
    """A figure of the tail estimated from its sample, with its 95% interval."""

    value: float
    low: float
    high: float


@frozen
class Totals:
    """How many chunks and parent messages state a narrative.

    `chunks_exact` and `parents_exact` count those System 2 confirmed in the
    exact set. With `estimated`, `tail_chunks` is the tail's size, the sample's
    `tail_answered` chunks have a confirmation of which `tail_confirmed` confirm,
    and `chunks_tail` and `parents_tail` estimate the tail's share; else those
    are None.
    """

    chunks_exact: int
    parents_exact: int
    estimated: bool
    tail_chunks: int
    tail_answered: int
    tail_confirmed: int
    chunks_tail: Estimate | None
    parents_tail: Estimate | None

    @property
    def chunks_total(self) -> float:
        """Return the exact chunks plus the tail's estimate, if any."""
        tail = 0.0 if self.chunks_tail is None else self.chunks_tail.value
        return self.chunks_exact + tail

    @property
    def parents_total(self) -> float:
        """Return the exact parents plus the tail's estimate, if any."""
        tail = 0.0 if self.parents_tail is None else self.parents_tail.value
        return self.parents_exact + tail


def sample_value(verdict: Verdict | None, *, confirmed: bool | None) -> bool | None:
    """Return a sampled chunk's value for `count_totals` from both systems' answers.

    None when System 1 gave no answer; False when it says the chunk does not
    state; else System 2's confirmation, None when it gave none.
    """
    if verdict is None:
        return None
    if verdict != "states":
        return False
    return confirmed


def count_totals(
    exact_confirmed: Collection[str],
    sample: Mapping[str, bool | None] | None,
    *,
    tail_chunks: int,
    parents: Mapping[str, str],
) -> Totals:
    """Return a narrative's totals from its confirmed chunks and its tail sample.

    `exact_confirmed` holds the exact set's confirmed chunks; `sample` maps each
    sampled chunk to whether it counts as stating it: False when System 1 said it
    does not state it or System 2 did not confirm it, None when a call got no
    answer; `sample` is None when the tail was not sampled. A None chunk counts
    nowhere. The tail's chunks are the confirmed share of the
    sample times `tail_chunks`, with the Wilson interval; its parents scale that
    by the sample's parents new to the exact set per confirmed sampled chunk.
    `parents` maps each chunk to its message.
    """
    exact_parents = {parents[c] for c in exact_confirmed}
    if sample is None:
        return Totals(
            chunks_exact=len(exact_confirmed),
            parents_exact=len(exact_parents),
            estimated=False,
            tail_chunks=tail_chunks,
            tail_answered=0,
            tail_confirmed=0,
            chunks_tail=None,
            parents_tail=None,
        )
    answered = [c for c, v in sample.items() if v is not None]
    confirmed = [c for c, v in sample.items() if v]
    chunks_tail = parents_tail = None
    if answered:
        low, high = wilson(len(confirmed), len(answered))
        share = len(confirmed) / len(answered)
        chunks_tail = Estimate(
            share * tail_chunks, low * tail_chunks, high * tail_chunks
        )
        new = {parents[c] for c in confirmed} - exact_parents
        ratio = len(new) / len(confirmed) if confirmed else 0.0
        parents_tail = Estimate(
            chunks_tail.value * ratio, chunks_tail.low * ratio, chunks_tail.high * ratio
        )
    return Totals(
        chunks_exact=len(exact_confirmed),
        parents_exact=len(exact_parents),
        estimated=True,
        tail_chunks=tail_chunks,
        tail_answered=len(answered),
        tail_confirmed=len(confirmed),
        chunks_tail=chunks_tail,
        parents_tail=parents_tail,
    )


def bound_decisions(
    exact_passages: int, narratives: int, *, settings: CountConfig
) -> int:
    """Return the most System 1 decisions counting may take.

    `exact_passages` sums the passages of every exact (narrative, family) pair;
    each of the `narratives` may then sample `tail_sample` chunks of one passage.
    """
    return exact_passages + narratives * settings.tail_sample


def check_count(
    exact_passages: int,
    narratives: int,
    *,
    spent: int,
    counts: CountConfig,
    support: SupportConfig,
) -> None:
    """Refuse to count when the most it may take and `spent` exceed `max_decisions`.

    `spent` counts the System 1 decisions chunk naming made before counting.

    Raises:
        ConfigError: The total is above the limit.
    """
    most = bound_decisions(exact_passages, narratives, settings=counts)
    if spent + most > support.max_decisions:
        raise ConfigError(
            f"counting the chunks of {narratives} narratives may take {most} System 1 "
            f"decisions ({exact_passages} exact, at most {counts.tail_sample} per "
            f"sampled tail) after the {spent} already made, above "
            f"support.max_decisions ({support.max_decisions}); raise "
            "support.max_decisions, or lower chunk_naming.exact_depth or "
            "chunk_naming.tail_sample"
        )


def judge_count(parents_exact: int, *, settings: SupportConfig) -> Judgement:
    """Return a counted narrative's status from its confirmed parent messages.

    No covering set is chosen: with at least `min_support_texts` it is
    `selected`, with none `unsupported`, else `review` as `low_support`.
    """
    if parents_exact >= settings.min_support_texts:
        return Judgement("selected")
    if parents_exact == 0:
        return Judgement("unsupported")
    return Judgement("review", "low_support")

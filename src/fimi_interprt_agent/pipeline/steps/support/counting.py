"""Counting a narrative's chunks: shortlist by similarity, tail sample and estimates.

System 1 reads a narrative's own clusters' chunks and the most similar chunks of its
topics exactly, a step of ranks at a time, while it still finds enough in the last
ranks read; one read to the full depth that still finds enough there has a random
sample of the chunks beyond estimate how many more state it.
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
)

# The normal quantile of a two-sided 95% interval.
_Z_95 = 1.959963984540054


class CountConfig(Schema):
    """How the chunks that state a narrative are counted."""

    exact_depth: PositiveInt = Field(
        default=1500,
        description="System 1 reads at most this many chunks of a narrative's "
        "topics, the most similar to its sentence, and every chunk of its own "
        "clusters",
    )
    exact_step: PositiveInt = Field(
        default=250,
        description="those chunks are read this many ranks at a time; a narrative "
        "goes on to the next step only while its last tail_window ranks read pass "
        "min_tail_share",
    )
    tail_window: PositiveInt = Field(
        default=250,
        description="the last ranks read whose share of chunks System 1 says state "
        "decides whether the next step, and past exact_depth the sample, is read",
    )
    min_tail_share: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description="from this share in tail_window, the next step is read, and a "
        "random sample of the chunks beyond exact_depth estimates how many state it",
    )
    tail_sample: PositiveInt = Field(default=1000, description="chunks in that sample")
    confirm_sample: PositiveInt | None = Field(
        default=30,
        description="System 2 confirms at most this many of a narrative's chunk "
        "families System 1 says state it, drawn at random from the exact set and "
        "the tail sample in proportion to them, and the counts are scaled by the "
        "share it confirms; null: every one",
    )

    @model_validator(mode="after")
    def _window_within_step(self) -> Self:
        for name, value in (
            ("exact_step", self.exact_step),
            ("exact_depth", self.exact_depth),
        ):
            if self.tail_window > value:
                raise ValueError(
                    f"tail_window {self.tail_window} is above {name} {value}; "
                    f"lower chunk_naming.tail_window or raise chunk_naming.{name}"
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
    """The chunks System 1 reads exactly for one narrative, step by step, and beyond.

    Chunks are rows of the chunk index. `top` holds the first `exact_depth` of the
    narrative's pool by similarity and `own` its own clusters' chunks, read from
    the first step whatever their rank; `depth` counts the ranks of `top` read so
    far. `ranks` gives each chunk of `top` and `own` its rank in the pool from 0,
    an own-cluster chunk outside the pool none. `tail` holds the pool beyond
    `exact_depth` outside its own clusters, by rank, and `tail_ranks` their
    ranks; `tail_size` counts them, and stays when `slim` drops the tail.
    """

    top: tuple[int, ...]
    own: tuple[int, ...]
    depth: int
    ranks: Mapping[int, int]
    tail: NDArray[np.intp]
    tail_ranks: NDArray[np.intp]
    tail_size: int

    @property
    def exact(self) -> tuple[int, ...]:
        """Return the chunks read so far: the ranks of `top` read, then `own`."""
        return tuple(dict.fromkeys([*self.top[: self.depth], *self.own]))

    @property
    def deepest(self) -> tuple[int, ...]:
        """Return the chunks read if every step is taken, for the guard."""
        return tuple(dict.fromkeys([*self.top, *self.own]))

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
    """Return a narrative's shortlist of its `pool` of chunk rows, its first step read.

    `scores` are the pool's cosine similarities to the narrative's sentence, in
    the order of `pool`; ties keep that order. `own` holds the rows of its own
    clusters' chunks. The first step reads the first `exact_step` ranks and `own`.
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
    return Shortlist(
        top=tuple(top),
        own=tuple(own_rows.tolist()),
        depth=min(settings.exact_step, len(top)),
        ranks=ranks,
        tail=ranked[outside],
        tail_ranks=outside,
        tail_size=len(outside),
    )


def window(found: Shortlist, *, settings: CountConfig) -> tuple[int, ...]:
    """Return the chunks of the last `tail_window` ranks read."""
    return found.top[max(found.depth - settings.tail_window, 0) : found.depth]


def _passes(found: Shortlist, stating: Collection[int], settings: CountConfig) -> bool:
    last = window(found, settings=settings)
    if not last:
        return False
    return sum(c in stating for c in last) / len(last) >= settings.min_tail_share


def continues(
    found: Shortlist, stating: Collection[int], *, settings: CountConfig
) -> bool:
    """Tell whether a narrative reads its next step of ranks.

    It does while ranks of `top` are left and at least `min_tail_share` of the
    window's chunks are in `stating`, the rows System 1 says state it.
    """
    return found.depth < len(found.top) and _passes(found, stating, settings)


def advance(
    found: Shortlist, *, settings: CountConfig
) -> tuple[Shortlist, tuple[int, ...]]:
    """Return the shortlist one step deeper, and the rows that step reads anew.

    Own-cluster chunks among them were read in the first step and are left out.
    """
    stop = min(found.depth + settings.exact_step, len(found.top))
    own = set(found.own)
    new = tuple(r for r in found.top[found.depth : stop] if r not in own)
    return evolve(found, depth=stop), new


def samples_tail(
    found: Shortlist, stating: Collection[int], *, settings: CountConfig
) -> bool:
    """Tell whether the chunks beyond the depth are sampled.

    Only a narrative read to `exact_depth` whose tail is not empty and whose
    window still passes `min_tail_share` is; one that stopped earlier, or whose
    pool is no deeper, is not.
    """
    reached = found.depth >= settings.exact_depth
    return reached and found.tail_size > 0 and _passes(found, stating, settings)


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


def draw_confirmations(
    exact: Sequence[str],
    tail: Sequence[str],
    *,
    settings: CountConfig,
    rng: np.random.Generator,
) -> tuple[list[str], list[str]]:
    """Return the families System 2 confirms, of the exact set and of the tail.

    `exact` and `tail` are a narrative's families System 1 says state it. All of
    them when `confirm_sample` is None or they are no more; else `confirm_sample`
    drawn without replacement, split in proportion to the two, at least one from
    each that has any; each part keeps its input order. Nothing is drawn from
    `rng` when all are taken.
    """
    size = settings.confirm_sample
    if size is None or len(exact) + len(tail) <= size:
        return list(exact), list(tail)
    share = round(size * len(exact) / (len(exact) + len(tail)))
    if exact:
        share = max(share, 1)
    if tail:
        share = min(share, size - 1)
    from_exact = min(share, len(exact))
    from_tail = min(size - from_exact, len(tail))
    from_exact = min(size - from_tail, len(exact))
    return _draw(exact, from_exact, rng), _draw(tail, from_tail, rng)


def _draw(items: Sequence[str], count: int, rng: np.random.Generator) -> list[str]:
    if count >= len(items):
        return list(items)
    picked = set(rng.choice(len(items), size=count, replace=False).tolist())
    return [item for i, item in enumerate(items) if i in picked]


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
    """A figure estimated from a sample, with its 95% interval.

    `estimated` is False when it was counted outright, its bounds then equal to
    it.
    """

    value: float
    low: float
    high: float
    estimated: bool = True

    @classmethod
    def counted(cls, value: int) -> Estimate:
        """Return a figure counted outright."""
        return cls(float(value), float(value), float(value), estimated=False)


@frozen
class CountedChunk:
    """A chunk read about a narrative, as the counts see it.

    `states` is System 1's: True when it says the chunk states the narrative,
    None when its call got no answer. `asked` tells whether System 2 was asked
    about the chunk's family, and `confirmed` is its answer, None when it was
    not asked or gave none. `sampled` marks a chunk of the tail sample.
    """

    chunk: str
    parent: str
    sampled: bool
    states: bool | None
    asked: bool
    confirmed: bool | None


@frozen
class Totals:
    """How many chunks and parent messages state a narrative.

    In the exact set, System 1 says `yes_chunks` chunks of `yes_parents`
    messages state it, and System 2 confirmed `confirmed_chunks` of
    `confirmed_parents`, the messages evidence quotes. `chunks_exact` and
    `parents_exact` scale the yes counts by the confirmed share of what System 2
    read; they are counted outright when it read every yes family. With a tail
    sample, `tail_chunks` is the tail's size, System 1 answered about
    `tail_answered` sampled chunks and said `tail_yes` state it, System 2
    answered about `tail_confirm_answered` of those and confirmed
    `tail_confirmed`; `chunks_tail` and `parents_tail` estimate the tail, else
    None.
    """

    yes_chunks: int
    yes_parents: int
    confirmed_chunks: int
    confirmed_parents: int
    chunks_exact: Estimate
    parents_exact: Estimate
    tail_chunks: int
    tail_answered: int
    tail_yes: int
    tail_confirm_answered: int
    tail_confirmed: int
    chunks_tail: Estimate | None
    parents_tail: Estimate | None

    @property
    def tail_estimated(self) -> bool:
        """Tell whether the tail was sampled and estimated."""
        return self.chunks_tail is not None

    @property
    def estimated(self) -> bool:
        """Tell whether any figure is estimated rather than counted."""
        return self.tail_estimated or self.chunks_exact.estimated

    @property
    def chunks_total(self) -> float:
        """Return the exact chunks plus the tail's estimate, if any."""
        tail = 0.0 if self.chunks_tail is None else self.chunks_tail.value
        return self.chunks_exact.value + tail

    @property
    def parents_total(self) -> float:
        """Return the exact parents plus the tail's estimate, if any."""
        tail = 0.0 if self.parents_tail is None else self.parents_tail.value
        return self.parents_exact.value + tail


def count_totals(reads: Sequence[CountedChunk], *, tail_chunks: int) -> Totals:
    """Return a narrative's totals from its chunks read and both systems' answers.

    The exact set's chunks are the yes chunks times the share of the yes chunks
    System 2 answered about that it confirmed, with the Wilson interval of that
    share. Its parents are the yes parents times the share of the parents with a
    chunk System 2 answered about that have a confirmed one. Both are counted
    outright when System 2 was asked about every yes chunk; a yes chunk whose
    call failed then counts nowhere. The tail's chunks are `tail_chunks` times
    System 1's yes share of the sample times System 2's confirmed share of the
    sample's yes chunks it answered about; its interval multiplies the bounds of
    the two shares. Its parents scale that by the parents new to the exact set
    per confirmed sampled chunk.
    """
    exact = [r for r in reads if not r.sampled]
    yes = [r for r in exact if r.states]
    answered = [r for r in yes if r.asked and r.confirmed is not None]
    confirmed = [r for r in answered if r.confirmed]
    yes_parents = {r.parent for r in yes}
    confirmed_parents = {r.parent for r in confirmed}
    if all(r.asked for r in yes):
        chunks_exact = Estimate.counted(len(confirmed))
        parents_exact = Estimate.counted(len(confirmed_parents))
    else:
        chunks_exact = _scaled(len(yes), len(confirmed), len(answered))
        parents_exact = _scaled(
            len(yes_parents),
            len(confirmed_parents),
            len({r.parent for r in answered}),
        )
    tail = [r for r in reads if r.sampled]
    told = [r for r in tail if r.states is not None]
    tail_yes = [r for r in told if r.states]
    checked = [r for r in tail_yes if r.asked and r.confirmed is not None]
    tail_confirmed = [r for r in checked if r.confirmed]
    chunks_tail = parents_tail = None
    if told and (checked or not tail_yes):
        chunks_tail = _tail(
            len(tail_yes), len(told), tail_confirmed, checked, tail_chunks
        )
        new = {r.parent for r in tail_confirmed} - confirmed_parents
        ratio = len(new) / len(tail_confirmed) if tail_confirmed else 0.0
        parents_tail = Estimate(
            chunks_tail.value * ratio, chunks_tail.low * ratio, chunks_tail.high * ratio
        )
    return Totals(
        yes_chunks=len(yes),
        yes_parents=len(yes_parents),
        confirmed_chunks=len(confirmed),
        confirmed_parents=len(confirmed_parents),
        chunks_exact=chunks_exact,
        parents_exact=parents_exact,
        tail_chunks=tail_chunks,
        tail_answered=len(told),
        tail_yes=len(tail_yes),
        tail_confirm_answered=len(checked),
        tail_confirmed=len(tail_confirmed),
        chunks_tail=chunks_tail,
        parents_tail=parents_tail,
    )


def _scaled(total: int, successes: int, trials: int) -> Estimate:
    """Return `total` times the share of `successes` in `trials`, with its interval.

    With no trial the share is unknown: 0, between 0 and 1.
    """
    if not trials:
        return Estimate(0.0, 0.0, float(total))
    low, high = wilson(successes, trials)
    return Estimate(total * successes / trials, total * low, total * high)


def _tail(
    yes: int,
    told: int,
    confirmed: Sequence[CountedChunk],
    checked: Sequence[CountedChunk],
    size: int,
) -> Estimate:
    low_1, high_1 = wilson(yes, told)
    share_1 = yes / told
    if not checked:
        return Estimate(0.0, 0.0, size * high_1)
    low_2, high_2 = wilson(len(confirmed), len(checked))
    share_2 = len(confirmed) / len(checked)
    return Estimate(
        size * share_1 * share_2, size * low_1 * low_2, size * high_1 * high_2
    )


def bound_decisions(
    exact_passages: int, narratives: int, *, settings: CountConfig
) -> int:
    """Return the most System 1 decisions counting may take.

    `exact_passages` sums the passages of every (narrative, family) pair read if
    every narrative takes every step; each of the `narratives` may then sample
    `tail_sample` chunks of one passage.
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


def check_confirm_bound(
    narratives: int, *, counts: CountConfig, support: SupportConfig
) -> None:
    """Refuse to count when System 2 may be asked more than `max_confirm_calls`.

    The bound is `confirm_sample` per narrative; without it the pairs are counted
    once System 1 has read, by `steps.check_confirm_calls`.

    Raises:
        ConfigError: The bound is above the limit.
    """
    if counts.confirm_sample is None:
        return
    most = narratives * counts.confirm_sample
    if most > support.max_confirm_calls:
        raise ConfigError(
            f"confirming {narratives} narratives may take {most} System 2 calls "
            f"({counts.confirm_sample} each), above support.max_confirm_calls "
            f"({support.max_confirm_calls}); raise support.max_confirm_calls or "
            "lower chunk_naming.confirm_sample"
        )


def judge_count(totals: Totals, *, settings: SupportConfig) -> Judgement:
    """Return a counted narrative's status from its parent messages.

    No covering set is chosen. With no confirmed parent it is `unsupported`;
    with an estimate of exact parents of at least `min_support_texts` it is
    `selected`, else `review` as `low_support`.
    """
    if totals.confirmed_parents == 0:
        return Judgement("unsupported")
    if totals.parents_exact.value >= settings.min_support_texts:
        return Judgement("selected")
    return Judgement("review", "low_support")

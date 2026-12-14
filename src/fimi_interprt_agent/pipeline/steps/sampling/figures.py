"""Figures of a sampling run: statuses, set sizes and similarity percentiles."""

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
from attrs import frozen
from numpy.typing import NDArray

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.index.search import MessageIndex
from fimi_interprt_agent.pipeline.steps.sampling import families
from fimi_interprt_agent.pipeline.steps.sampling.sets import (
    SET_NAMES,
    STATUSES,
    SampleSets,
)

_PERCENTILES = (5, 25, 50, 75, 95)


@frozen
class Spread:
    """Percentiles 5, 25, 50, 75 and 95 of `count` values; None when there are none."""

    count: int
    p5: float | None
    p25: float | None
    p50: float | None
    p75: float | None
    p95: float | None


@frozen
class SizeRange:
    """Smallest, median and largest size of one set over the clusters that got sets."""

    min: int
    median: float
    max: int


@frozen
class Figures:
    """What a sampling run found, over every cluster of the index.

    `clusters` counts clusters per status and `set_sizes` covers the clusters whose
    status is not `too_small`. The similarities are cosine: of members to their own
    centroid, of near-set messages to the centroid, of members of other clusters to
    the centroid, and of each member to its most similar fellow member.
    """

    clusters: Mapping[str, int]
    set_sizes: Mapping[str, SizeRange]
    members: int
    families: int
    member_to_centroid: Spread
    near_to_centroid: Spread
    other_members_to_centroid: Spread
    top_member_similarity: Spread


def summarise(index: MessageIndex, samples: Sequence[SampleSets]) -> Figures:
    """Return the figures of `samples`, one per cluster of `index`."""
    statuses = Counter(sample.status for sample in samples)
    with_sets = [sample for sample in samples if sample.status != "too_small"]
    cluster_ids = sorted(index.cluster_codes)
    centroids = np.stack([search.centroid(index, c) for c in cluster_ids])
    clustered = np.flatnonzero(index.codes >= 0)
    to_centroids = index.vectors[clustered] @ centroids.T
    own = index.codes[clustered][:, None] == np.array(
        [index.cluster_codes[c] for c in cluster_ids]
    )
    position = {cluster_id: row for row, cluster_id in enumerate(cluster_ids)}
    near = [
        float(search.vector(index, message_id) @ centroids[position[s.cluster_id]])
        for s in with_sets
        for message_id in s.near
    ]
    top = [families.top_similarity(index, c) for c in cluster_ids]
    return Figures(
        clusters={status: statuses[status] for status in STATUSES},
        set_sizes={
            name: _size_range([len(getattr(s, name)) for s in with_sets])
            for name in SET_NAMES
        },
        members=len(clustered),
        families=sum(sample.families for sample in samples),
        member_to_centroid=_spread(to_centroids[own]),
        near_to_centroid=_spread(np.array(near)),
        other_members_to_centroid=_spread(to_centroids[~own]),
        top_member_similarity=_spread(np.concatenate(top)),
    )


def _spread(values: NDArray[np.floating]) -> Spread:
    if len(values) == 0:
        return Spread(len(values), None, None, None, None, None)
    p5, p25, p50, p75, p95 = (float(v) for v in np.percentile(values, _PERCENTILES))
    return Spread(len(values), p5, p25, p50, p75, p95)


def _size_range(sizes: list[int]) -> SizeRange:
    if not sizes:
        return SizeRange(0, 0.0, 0)
    return SizeRange(min(sizes), float(np.median(sizes)), max(sizes))

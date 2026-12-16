"""Exact cosine nearest-message search over unit-length vectors; pure, numpy only."""

from collections.abc import Mapping, Sequence

import numpy as np
from attrs import frozen
from numpy.typing import NDArray


@frozen(eq=False)
class MessageIndex:
    """Messages with unit-length float32 vectors and their clusters.

    `cluster_ids` holds None for a message in no cluster. `rows` and `codes` are
    derived by `build`: each id's row, and each message's cluster as an integer
    (-1 for none) with `cluster_codes` mapping a cluster id to its integer.
    """

    ids: tuple[str, ...]
    vectors: NDArray[np.float32]
    cluster_ids: tuple[str | None, ...]
    rows: Mapping[str, int]
    codes: NDArray[np.int32]
    cluster_codes: Mapping[str, int]


@frozen(eq=False)
class ChunkIndex:
    """Chunks indexed as messages are, and the message each was cut from.

    `index` holds the chunks with their own vectors and clusters; `parents` maps
    each chunk id to its message's id.
    """

    index: MessageIndex
    parents: Mapping[str, str]


@frozen
class Neighbour:
    """One search hit."""

    id: str
    similarity: float


def build(
    ids: Sequence[str],
    vectors: NDArray[np.floating],
    cluster_ids: Sequence[str | None],
) -> MessageIndex:
    """Return an index over `vectors` normalised to unit length.

    Raises ValueError if the shapes disagree, an id repeats or a vector is zero.
    """
    if vectors.ndim != 2:
        raise ValueError(f"vectors must be 2-D, got {vectors.ndim}-D")
    if not len(ids) == len(cluster_ids) == vectors.shape[0]:
        raise ValueError(
            f"{len(ids)} ids, {len(cluster_ids)} cluster ids and "
            f"{vectors.shape[0]} vectors must have equal length"
        )
    rows = {message_id: row for row, message_id in enumerate(ids)}
    if len(rows) != len(ids):
        raise ValueError(f"ids must be unique, {len(ids) - len(rows)} repeat")
    # A copy: dividing in place below must not change the caller's array.
    unit = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(unit, axis=1)
    if not np.all(norms > 0):
        raise ValueError(f"{int(np.sum(~(norms > 0)))} vectors are zero")
    unit /= norms[:, None]
    cluster_codes: dict[str, int] = {}
    for cluster_id in cluster_ids:
        if cluster_id is not None:
            cluster_codes.setdefault(cluster_id, len(cluster_codes))
    codes = np.array(
        [-1 if c is None else cluster_codes[c] for c in cluster_ids], dtype=np.int32
    )
    return MessageIndex(
        ids=tuple(ids),
        vectors=unit,
        cluster_ids=tuple(cluster_ids),
        rows=rows,
        codes=codes,
        cluster_codes=cluster_codes,
    )


def nearest(
    index: MessageIndex,
    query: NDArray[np.floating],
    k: int,
    *,
    within: str | None = None,
    outside: str | None = None,
) -> list[Neighbour]:
    """Return the `k` messages most similar to `query`, best first, ties by id.

    `within` keeps only members of that cluster and `outside` drops them. Raises
    KeyError for an unknown cluster and ValueError for a zero or misshapen query.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    unit = _unit(query, index.vectors.shape[1])
    valid = None
    if within is not None:
        valid = index.codes == _code(index, within)
    if outside is not None:
        keep = index.codes != _code(index, outside)
        valid = keep if valid is None else valid & keep

    # Score every row and mask afterwards: selecting rows first would copy the matrix.
    scores = index.vectors @ unit
    available = len(index.ids)
    if valid is not None:
        scores = np.where(valid, scores, -np.inf)
        available = int(valid.sum())
    size = min(k, available)
    if size == 0:
        return []
    part = np.argpartition(scores, len(scores) - size)[len(scores) - size :]
    # Take every row tied with the size-th score so the cut falls by id, not by chance.
    candidates = np.flatnonzero(scores >= scores[part].min())
    ordered = sorted(candidates.tolist(), key=lambda i: (-scores[i], index.ids[i]))
    return [Neighbour(index.ids[i], float(scores[i])) for i in ordered[:size]]


def centroid(index: MessageIndex, cluster_id: str) -> NDArray[np.float32]:
    """Return the unit-length mean of the cluster's vectors; KeyError if unknown."""
    rows = np.flatnonzero(index.codes == _code(index, cluster_id))
    mean = index.vectors[rows].mean(axis=0, dtype=np.float64)
    return _unit(mean, index.vectors.shape[1])


def members(index: MessageIndex, cluster_id: str) -> tuple[str, ...]:
    """Return the ids of the cluster's messages, sorted; KeyError if unknown."""
    rows = np.flatnonzero(index.codes == _code(index, cluster_id))
    return tuple(sorted(index.ids[i] for i in rows))


def vector(index: MessageIndex, message_id: str) -> NDArray[np.float32]:
    """Return the unit-length vector of a message; KeyError if unknown."""
    return index.vectors[index.rows[message_id]]


def _code(index: MessageIndex, cluster_id: str) -> int:
    try:
        return index.cluster_codes[cluster_id]
    except KeyError:
        raise KeyError(f"unknown cluster id {cluster_id}") from None


def _unit(query: NDArray[np.floating], dim: int) -> NDArray[np.float32]:
    if query.shape != (dim,):
        raise ValueError(f"query must have shape ({dim},), got {query.shape}")
    norm = np.linalg.norm(query)
    if not norm > 0:
        raise ValueError("query is a zero vector")
    return (query / norm).astype(np.float32)

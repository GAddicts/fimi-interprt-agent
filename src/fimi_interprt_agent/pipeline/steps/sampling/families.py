"""Duplicate families: equal texts or, inside one cluster, near-identical vectors."""

import re
from collections.abc import Iterator, Mapping, Sequence

import numpy as np
from attrs import frozen
from numpy.typing import NDArray

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.index.search import MessageIndex

_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)


@frozen
class Family:
    """Members that duplicate each other, sorted, and the one that stands for them."""

    representative: str
    members: tuple[str, ...]


def normalise(text: str) -> str:
    """Return `text` case-folded, without URLs and with whitespace collapsed."""
    return " ".join(_URL.sub(" ", text).casefold().split())


def group(
    index: MessageIndex,
    texts: Mapping[str, str],
    cluster_id: str,
    *,
    duplicate_similarity: float,
    block_rows: int = 256,
) -> tuple[Family, ...]:
    """Return the cluster's families, sorted by representative.

    Two members join when their normalised texts are equal and not empty, or their
    cosine similarity is at least `duplicate_similarity`; families are the connected
    groups. The representative is the member most similar to the centroid, ties by
    id. Similarities are computed `block_rows` rows at a time, so memory grows with
    the cluster's size, not its square.
    """
    ids = search.members(index, cluster_id)
    vectors = index.vectors[[index.rows[message_id] for message_id in ids]]
    keys = _text_keys([normalise(texts[message_id]) for message_id in ids])
    labels = np.arange(len(ids))
    # Each member takes the smallest label among its neighbours until nothing
    # changes; a label is then the smallest row of its connected group.
    while True:
        previous = labels
        smallest = np.full(keys.max() + 1, len(ids))
        np.minimum.at(smallest, keys, labels)
        labels = np.minimum(labels, smallest[keys])
        for start, similar in _similar_blocks(
            vectors, duplicate_similarity, block_rows
        ):
            neighbour = np.where(similar, labels[None, :], len(ids)).min(axis=1)
            stop = start + len(neighbour)
            labels[start:stop] = np.minimum(labels[start:stop], neighbour)
        while not np.array_equal(labels, labels[labels]):
            labels = labels[labels]
        if np.array_equal(labels, previous):
            break

    relevance = vectors @ search.centroid(index, cluster_id)
    groups: dict[int, list[int]] = {}
    for row, label in enumerate(labels.tolist()):
        groups.setdefault(label, []).append(row)
    families = [
        Family(
            representative=ids[min(rows, key=lambda r: (-relevance[r], ids[r]))],
            members=tuple(ids[r] for r in rows),
        )
        for rows in groups.values()
    ]
    return tuple(sorted(families, key=lambda family: family.representative))


def group_texts(ids: Sequence[str], texts: Mapping[str, str]) -> tuple[Family, ...]:
    """Return families of messages whose normalised texts are equal, by representative.

    For messages outside any cluster, where no similarity is computed; an empty
    text stays alone. The representative is the smallest id.
    """
    groups: dict[str, list[str]] = {}
    for message_id in sorted(ids):
        key = normalise(texts[message_id]) or f"\0{message_id}"
        groups.setdefault(key, []).append(message_id)
    return tuple(
        sorted(
            (Family(members[0], tuple(members)) for members in groups.values()),
            key=lambda family: family.representative,
        )
    )


def top_similarity(
    index: MessageIndex, cluster_id: str, *, block_rows: int = 256
) -> NDArray[np.float32]:
    """Return, per member in id order, its highest similarity to another member.

    A cluster of one member gives an empty array.
    """
    ids = search.members(index, cluster_id)
    vectors = index.vectors[[index.rows[message_id] for message_id in ids]]
    if len(ids) < 2:
        return np.empty(0, dtype=np.float32)
    best = np.empty(len(ids), dtype=np.float32)
    for start in range(0, len(ids), block_rows):
        block = vectors[start : start + block_rows] @ vectors.T
        rows = np.arange(len(block))
        block[rows, start + rows] = -np.inf
        best[start : start + len(block)] = block.max(axis=1)
    return best


def _text_keys(normalised: list[str]) -> NDArray[np.intp]:
    """Return a code per text, equal for equal texts and unique for an empty one."""
    codes: dict[str, int] = {}
    keys = []
    for row, text in enumerate(normalised):
        key = text if text else f"\0{row}"
        keys.append(codes.setdefault(key, len(codes)))
    return np.array(keys, dtype=np.intp)


def _similar_blocks(
    vectors: NDArray[np.float32], threshold: float, block_rows: int
) -> Iterator[tuple[int, NDArray[np.bool_]]]:
    for start in range(0, len(vectors), block_rows):
        yield start, vectors[start : start + block_rows] @ vectors.T >= threshold

"""Draw a cluster's reading, held-back and outside sets from its duplicate families."""

import hashlib
from collections.abc import Mapping, Sequence
from typing import Literal, Self

import numpy as np
from attrs import frozen
from numpy.typing import NDArray
from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from nuikit.config import Schema

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.index.search import MessageIndex
from fimi_interprt_agent.pipeline.steps.sampling import families

type Status = Literal["too_small", "one_test_set", "sampled"]

STATUSES: tuple[Status, ...] = ("too_small", "one_test_set", "sampled")
SET_NAMES = ("reading", "revise", "confirm", "near", "far")


class SamplingConfig(Schema):
    """How a cluster's sets are drawn; similarities are cosine."""

    duplicate_similarity: float = Field(
        default=0.995, ge=-1, le=1, description="members this similar are one family"
    )
    min_families: PositiveInt = Field(
        default=8, description="fewer families: the cluster gets no sets"
    )
    three_sets_min: PositiveInt = Field(
        default=30,
        description="fewer families: half of them confirm and none are held to revise",
    )
    held_back_share: float = Field(
        default=0.2,
        gt=0,
        lt=0.5,
        description="share of the families in each of the revise and confirm sets",
    )
    held_back_min: PositiveInt = Field(
        default=8,
        description="families; bounds for the size of each of revise and confirm",
    )
    held_back_max: PositiveInt = Field(
        default=60,
        description="families; bounds for the size of each of revise and confirm",
    )
    nr_docs: PositiveInt = Field(default=30, description="messages the MMR pick reads")
    nr_candidates: PositiveInt = Field(
        default=50,
        description="reading-pool messages nearest the centroid it picks among",
    )
    diversity: float = Field(
        default=0.5, ge=0, le=1, description="0: only relevance; 1: only diversity"
    )
    beyond: NonNegativeInt = Field(
        default=8,
        description="random reading-pool messages read besides the candidates",
    )
    near_size: NonNegativeInt = Field(
        default=12, description="non-members nearest the centroid, one per text"
    )
    far_size: NonNegativeInt = Field(
        default=12,
        description="random members of other clusters in the far band",
    )
    far_low_quantile: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description=(
            "lower edge of the far band: this quantile of the similarities to the "
            "cluster's centroid of all members of all other clusters"
        ),
    )
    far_high_quantile: float = Field(
        default=0.9,
        ge=0,
        le=1,
        description="upper edge of the far band, a quantile of the same similarities",
    )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        problems = [
            f"{low} ({getattr(self, low)}) exceeds {high} ({getattr(self, high)}); "
            f"lower {low} or raise {high}"
            for low, high in (
                ("min_families", "three_sets_min"),
                ("held_back_min", "held_back_max"),
                ("nr_docs", "nr_candidates"),
                ("far_low_quantile", "far_high_quantile"),
            )
            if getattr(self, low) > getattr(self, high)
        ]
        if 2 * self.held_back_min >= self.three_sets_min:
            problems.append(
                f"two held-back sets of held_back_min ({self.held_back_min}) leave no "
                f"reading pool below three_sets_min ({self.three_sets_min}); "
                "lower held_back_min or raise three_sets_min"
            )
        if problems:
            raise ValueError("; ".join(problems))
        return self


@frozen
class SampleSets:
    """A cluster's sets of message ids, each in a fixed order.

    `reading` is in MMR pick order followed by the extra random messages sorted by
    id; `revise`, `confirm` and `far` are sorted by id; `near` is nearest first.
    `families` counts the cluster's duplicate families.
    """

    cluster_id: str
    status: Status
    families: int
    reading: tuple[str, ...] = ()
    revise: tuple[str, ...] = ()
    confirm: tuple[str, ...] = ()
    near: tuple[str, ...] = ()
    far: tuple[str, ...] = ()


def cluster_rng(seed: int, cluster_id: str) -> np.random.Generator:
    """Return the generator of one cluster, fixed by `seed` and its id alone."""
    digest = hashlib.sha256(cluster_id.encode("utf-8")).digest()
    return np.random.default_rng([seed, int.from_bytes(digest[:8], "big")])


def draw(
    index: MessageIndex,
    texts: Mapping[str, str],
    cluster_id: str,
    *,
    settings: SamplingConfig,
    rng: np.random.Generator,
) -> SampleSets:
    """Return the sets of one cluster, drawn among its family representatives.

    `texts` maps every message id of the index to its text.
    """
    found = families.group(
        index, texts, cluster_id, duplicate_similarity=settings.duplicate_similarity
    )
    count = len(found)
    if count < settings.min_families:
        return SampleSets(cluster_id=cluster_id, status="too_small", families=count)
    shuffled = [found[i].representative for i in rng.permutation(count)]
    if count < settings.three_sets_min:
        status: Status = "one_test_set"
        revise: list[str] = []
        confirm = shuffled[: count // 2]
        pool = shuffled[count // 2 :]
    else:
        status = "sampled"
        held = int(settings.held_back_share * count)
        held = min(max(held, settings.held_back_min), settings.held_back_max)
        revise, confirm, pool = (
            shuffled[:held],
            shuffled[held : 2 * held],
            shuffled[2 * held :],
        )

    centroid = search.centroid(index, cluster_id)
    pool = sorted(pool)
    picked, candidates = mmr(
        _vectors(index, pool),
        centroid,
        nr_docs=settings.nr_docs,
        nr_candidates=settings.nr_candidates,
        diversity=settings.diversity,
    )
    considered = set(candidates)
    rest = [pool[i] for i in range(len(pool)) if i not in considered]
    extra = rng.choice(len(rest), size=min(settings.beyond, len(rest)), replace=False)
    return SampleSets(
        cluster_id=cluster_id,
        status=status,
        families=count,
        reading=(*(pool[i] for i in picked), *sorted(rest[i] for i in extra)),
        revise=tuple(sorted(revise)),
        confirm=tuple(sorted(confirm)),
        near=_near(index, texts, cluster_id, centroid, size=settings.near_size),
        far=_far(index, cluster_id, centroid, settings=settings, rng=rng),
    )


def mmr(
    vectors: NDArray[np.floating],
    centroid: NDArray[np.floating],
    *,
    nr_docs: int,
    nr_candidates: int,
    diversity: float,
) -> tuple[list[int], list[int]]:
    """Return the rows picked, in pick order, and the candidate rows, best first.

    The arithmetic of topikit's `select_representative_docs`: similarity is
    `1 / (1 + cosine distance)`; candidates are the `nr_candidates` rows most similar
    to `centroid`, ties by row; the pick starts from the best candidate and adds the
    one with the highest `(1 - diversity) * relevance - diversity * redundancy`, both
    min-max normalised over the remaining candidates, first row on ties. With no more
    candidates than `nr_docs`, every candidate is picked.
    """
    if len(vectors) == 0:
        return [], []
    unit = _unit_rows(np.asarray(vectors, dtype=np.float64))
    relevance = 1 / (
        2 - unit @ _unit_rows(np.asarray(centroid, dtype=np.float64)[None, :])[0]
    )
    candidates = sorted(range(len(unit)), key=lambda row: -relevance[row])[
        :nr_candidates
    ]
    if len(candidates) <= nr_docs:
        return candidates, candidates
    chosen = unit[candidates]
    similarity = 1 / (2 - chosen @ chosen.T)
    selected = [0]
    remaining = list(range(1, len(candidates)))
    while len(selected) < nr_docs and remaining:
        redundancy = similarity[np.ix_(remaining, selected)].max(axis=1)
        score = (1 - diversity) * _min_max(
            relevance[[candidates[i] for i in remaining]]
        ) - diversity * _min_max(redundancy)
        best = remaining[int(np.argmax(score))]
        selected.append(best)
        remaining.remove(best)
    return [candidates[i] for i in selected], candidates


def _vectors(index: MessageIndex, ids: Sequence[str]) -> NDArray[np.float32]:
    return index.vectors[[index.rows[message_id] for message_id in ids]]


def _unit_rows(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def _min_max(values: NDArray[np.floating]) -> NDArray[np.floating]:
    """Scale to [0, 1]; a constant array becomes ones, as topikit does."""
    spread = np.ptp(values)
    return (values - values.min()) / spread if spread > 1e-9 else np.ones_like(values)


def _near(
    index: MessageIndex,
    texts: Mapping[str, str],
    cluster_id: str,
    centroid: NDArray[np.float32],
    *,
    size: int,
) -> tuple[str, ...]:
    scores = index.vectors @ centroid
    outside = np.flatnonzero(index.codes != index.cluster_codes[cluster_id])
    order = outside[np.argsort(-scores[outside], kind="stable")]
    seen: set[str] = set()
    near: list[str] = []
    for row in order.tolist():
        if len(near) == size:
            break
        message_id = index.ids[row]
        key = families.normalise(texts[message_id]) or f"\0{message_id}"
        if key not in seen:
            seen.add(key)
            near.append(message_id)
    return tuple(near)


def _far(
    index: MessageIndex,
    cluster_id: str,
    centroid: NDArray[np.float32],
    *,
    settings: SamplingConfig,
    rng: np.random.Generator,
) -> tuple[str, ...]:
    code = index.cluster_codes[cluster_id]
    others = np.flatnonzero((index.codes >= 0) & (index.codes != code))
    scores = (index.vectors @ centroid)[others]
    low, high = np.quantile(
        scores, [settings.far_low_quantile, settings.far_high_quantile]
    )
    in_band = (scores >= low) & (scores <= high)
    band = others[in_band]
    if len(band) >= settings.far_size:
        rows = rng.choice(band, size=settings.far_size, replace=False)
    else:
        distance = np.where(scores < low, low - scores, scores - high)[~in_band]
        closest = others[~in_band][np.argsort(distance, kind="stable")]
        rows = np.concatenate([band, closest[: settings.far_size - len(band)]])
    return tuple(sorted(index.ids[row] for row in rows.tolist()))

"""Sets come from family representatives, per cluster, with topikit's MMR."""

import math

import numpy as np
import pytest

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.steps.sampling import families, sets
from fimi_interprt_agent.pipeline.steps.sampling.sets import SamplingConfig

SIZES = {"a": 45, "b": 40, "c": 35}


def _corpus(sizes=SIZES, *, loose=20, duplicates=0, seed=0):
    """Return an index of clusters around random centres, and a text per message.

    The first `duplicates` members of each cluster repeat the text of the next ones.
    """
    rng = np.random.default_rng(seed)
    ids, vectors, clusters, texts = [], [], [], {}
    for cluster_id, size in sizes.items():
        centre = rng.normal(size=32)
        for i in range(size):
            message_id = f"{cluster_id}{i:03d}"
            ids.append(message_id)
            vectors.append(centre + rng.normal(scale=1.5, size=32))
            clusters.append(cluster_id)
            source = i + duplicates if i < duplicates else i
            texts[message_id] = f"text {cluster_id} {source}"
    for i in range(loose):
        ids.append(f"z{i:03d}")
        vectors.append(rng.normal(size=32))
        clusters.append(None)
        texts[f"z{i:03d}"] = f"loose {i // 2}"
    return search.build(ids, np.array(vectors), clusters), texts


def _cluster(families_count):
    return _corpus({"a": families_count, "b": 20}, loose=0)


def _draw(index, texts, cluster_id, *, seed=1, **settings):
    return sets.draw(
        index,
        texts,
        cluster_id,
        settings=SamplingConfig(**settings),
        rng=sets.cluster_rng(seed, cluster_id),
    )


@pytest.mark.parametrize(
    ("count", "status"),
    [(7, "too_small"), (8, "one_test_set"), (29, "one_test_set"), (30, "sampled")],
)
def test_status_changes_at_min_families_and_three_sets_min(count, status):
    index, texts = _cluster(count)

    drawn = _draw(index, texts, "a")

    assert (drawn.status, drawn.families) == (status, count)


def test_too_small_cluster_gets_no_sets():
    index, texts = _cluster(7)

    drawn = _draw(index, texts, "a")

    assert (drawn.reading, drawn.revise, drawn.confirm, drawn.near, drawn.far) == (
        (),
        (),
        (),
        (),
        (),
    )


def test_one_test_set_holds_half_the_families_for_confirming():
    index, texts = _cluster(13)

    drawn = _draw(index, texts, "a")

    assert (len(drawn.confirm), drawn.revise, len(drawn.reading)) == (6, (), 7)


def test_held_back_sets_take_their_share_within_min_and_max():
    index, texts = _cluster(60)

    drawn = _draw(index, texts, "a", held_back_share=0.25, held_back_max=14)

    assert (len(drawn.revise), len(drawn.confirm)) == (14, 14)


def test_sets_are_disjoint_and_no_family_spans_two_sets():
    index, texts = _corpus(duplicates=6)
    found = families.group(index, texts, "a", duplicate_similarity=0.97)
    family_of = {m: f.representative for f in found for m in f.members}

    drawn = _draw(index, texts, "a", nr_docs=5, nr_candidates=10, beyond=3)

    held = [*drawn.reading, *drawn.revise, *drawn.confirm]
    assert len(set(held)) == len(held) == 8 + 8 + 5 + 3
    assert len({family_of[m] for m in held}) == len(held)
    assert drawn.families == 39


def _reference_mmr(vectors, centroid, nr_docs, nr_candidates, diversity):
    """Topikit's `select_representative_docs` written out with plain Python."""

    def similarity(x, y):
        cosine = sum(a * b for a, b in zip(x, y, strict=True)) / (
            math.sqrt(sum(a * a for a in x)) * math.sqrt(sum(b * b for b in y))
        )
        return 1 / (1 + (1 - cosine))

    def normalise(values):
        spread = max(values) - min(values)
        if spread <= 1e-9:
            return [1.0] * len(values)
        return [(v - min(values)) / spread for v in values]

    relevance = [similarity(v, centroid) for v in vectors]
    candidates = sorted(range(len(vectors)), key=lambda i: -relevance[i])
    candidates = candidates[:nr_candidates]
    if len(candidates) <= nr_docs:
        return candidates
    selected, remaining = [0], set(range(1, len(candidates)))
    while len(selected) < nr_docs and remaining:
        order = list(remaining)
        redundancy = [
            max(
                similarity(vectors[candidates[i]], vectors[candidates[j]])
                for j in selected
            )
            for i in order
        ]
        score = [
            (1 - diversity) * r - diversity * s
            for r, s in zip(
                normalise([relevance[candidates[i]] for i in order]),
                normalise(redundancy),
                strict=True,
            )
        ]
        best = order[score.index(max(score))]
        selected.append(best)
        remaining.remove(best)
    return [candidates[i] for i in selected]


def test_mmr_pick_equals_topikits_arithmetic():
    rng = np.random.default_rng(3)
    vectors = rng.normal(size=(14, 5))
    centroid = vectors.mean(axis=0)

    picked, candidates = sets.mmr(
        vectors, centroid, nr_docs=5, nr_candidates=9, diversity=0.6
    )

    assert picked == _reference_mmr(vectors.tolist(), centroid.tolist(), 5, 9, 0.6)
    assert len(candidates) == 9


def test_same_seed_gives_the_same_sets_and_another_seed_other_held_back_sets():
    index, texts = _corpus()

    first = _draw(index, texts, "a", seed=1)
    again = _draw(index, texts, "a", seed=1)
    other = _draw(index, texts, "a", seed=2)

    assert first == again
    assert (first.revise, first.confirm) != (other.revise, other.confirm)


def test_drawing_clusters_in_reverse_order_gives_the_same_sets():
    index, texts = _corpus()

    forward = [_draw(index, texts, c) for c in ("a", "b", "c")]
    backward = [_draw(index, texts, c) for c in ("c", "b", "a")]

    assert forward == backward[::-1]


def test_near_set_holds_non_members_one_per_text():
    index, texts = _corpus()

    drawn = _draw(index, texts, "a")

    assert len(drawn.near) == 12
    assert not set(drawn.near) & set(search.members(index, "a"))
    assert len({texts[m] for m in drawn.near}) == 12


def _other_scores(index, cluster_id):
    centroid = search.centroid(index, cluster_id)
    others = [m for m in index.ids if m not in search.members(index, cluster_id)]
    others = [m for m in others if index.codes[index.rows[m]] >= 0]
    return {m: float(search.vector(index, m) @ centroid) for m in others}


def test_far_set_comes_from_the_quantile_band_when_it_holds_enough():
    index, texts = _corpus()
    scores = _other_scores(index, "a")
    low, high = np.quantile(list(scores.values()), [0.25, 0.75])

    drawn = _draw(index, texts, "a", far_low_quantile=0.25, far_high_quantile=0.75)

    within = [low <= scores[m] <= high for m in drawn.far]
    assert (len(drawn.far), all(within)) == (12, True)


def test_quantiles_zero_and_one_make_every_member_of_other_clusters_eligible():
    index, texts = _corpus()
    scores = _other_scores(index, "a")

    drawn = _draw(
        index, texts, "a", far_size=len(scores), far_low_quantile=0, far_high_quantile=1
    )

    assert set(drawn.far) == set(scores)
    assert not set(drawn.far) & set(search.members(index, "a"))


def test_far_set_fills_from_other_members_nearest_the_band_when_it_is_short():
    index, texts = _corpus()
    scores = _other_scores(index, "a")
    low, high = np.quantile(list(scores.values()), [0.5, 0.5])

    drawn = _draw(index, texts, "a", far_low_quantile=0.5, far_high_quantile=0.5)

    distance = {m: max(low - s, s - high, 0) for m, s in scores.items()}
    nearest = sorted(distance.values())[:12]
    assert sorted(distance[m] for m in drawn.far) == pytest.approx(nearest)


def test_same_seed_gives_the_same_far_set():
    index, texts = _corpus()

    first = _draw(index, texts, "a", seed=3)
    again = _draw(index, texts, "a", seed=3)

    assert first.far == again.far


def test_far_quantiles_must_be_ordered():
    with pytest.raises(ValueError, match="far_low_quantile"):
        SamplingConfig(far_low_quantile=0.9, far_high_quantile=0.5)

"""Families join members with equal normalised texts or near-identical vectors."""

import math

import numpy as np

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.steps.sampling import families


def _angle(degrees: float) -> list[float]:
    radians = math.radians(degrees)
    return [math.cos(radians), math.sin(radians), 0.0]


def _families(vectors, texts, threshold=0.97, block_rows=256):
    ids = [f"m{i}" for i in range(len(vectors))]
    index = search.build(ids, np.array(vectors, dtype=np.float32), ["c"] * len(ids))
    found = families.group(
        index,
        dict(zip(ids, texts, strict=True)),
        "c",
        duplicate_similarity=threshold,
        block_rows=block_rows,
    )
    return {family.members for family in found}, found


def test_equal_normalised_texts_join_though_their_vectors_differ():
    groups, _ = _families(
        [_angle(0), _angle(90), _angle(45)],
        ["Hello,  WORLD https://t.me/x", "hello, world", "other"],
    )

    assert groups == {("m0", "m1"), ("m2",)}


def test_near_identical_vectors_join_though_their_texts_differ():
    groups, _ = _families([_angle(0), _angle(1), _angle(60)], ["a", "b", "c"])

    assert groups == {("m0", "m1"), ("m2",)}


def test_chain_of_similar_pairs_forms_one_family():
    # 12 degrees apart: cosine 0.978 per step, 0.914 from end to end.
    groups, _ = _families([_angle(0), _angle(12), _angle(24)], ["a", "b", "c"])

    assert groups == {("m0", "m1", "m2")}


def test_representative_is_the_member_nearest_the_centroid():
    _, found = _families(
        [_angle(-40), _angle(0), _angle(40), _angle(20)], ["x", "a", "b", "x"]
    )

    duplicated = next(family for family in found if len(family.members) == 2)
    assert (duplicated.members, duplicated.representative) == (("m0", "m3"), "m3")


def test_cluster_larger_than_one_block_gives_the_families_of_one_block():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(30, 16))
    vectors = np.concatenate([base, base[:10] + rng.normal(scale=1e-3, size=(10, 16))])
    texts = [f"t{i % 25}" for i in range(40)]

    blocked, _ = _families(vectors, texts, block_rows=7)
    whole, _ = _families(vectors, texts, block_rows=1000)

    assert blocked == whole
    assert len(whole) < 30


def test_messages_outside_clusters_join_only_on_equal_normalised_texts():
    texts = {"m2": "Bread  is dear", "m1": "bread is dear", "m3": "", "m4": ""}

    found = families.group_texts(list(texts), texts)

    assert found == (
        families.Family("m1", ("m1", "m2")),
        families.Family("m3", ("m3",)),
        families.Family("m4", ("m4",)),
    )

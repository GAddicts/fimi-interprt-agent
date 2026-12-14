"""Figures count statuses and families and size the sets of clusters that got them."""

import numpy as np

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.steps.sampling import figures
from fimi_interprt_agent.pipeline.steps.sampling.sets import SampleSets


def _index():
    vectors = np.array([[1, 0], [1, 0.1], [0, 1], [0.1, 1], [1, 1]], dtype=np.float32)
    return search.build(
        ["a1", "a2", "b1", "b2", "z"], vectors, ["a", "a", "b", "b", None]
    )


def test_set_sizes_leave_out_clusters_too_small_for_sets():
    samples = [
        SampleSets(
            "a", "one_test_set", 2, reading=("a1",), confirm=("a2",), near=("z",)
        ),
        SampleSets("b", "too_small", 1),
    ]

    found = figures.summarise(_index(), samples)

    assert found.clusters == {"too_small": 1, "one_test_set": 1, "sampled": 0}
    assert (found.families, found.members) == (3, 4)
    assert (found.set_sizes["reading"].max, found.set_sizes["revise"].max) == (1, 0)
    assert found.near_to_centroid.count == 1


def test_similarities_split_own_members_from_other_members():
    samples = [SampleSets("a", "too_small", 2), SampleSets("b", "too_small", 2)]

    found = figures.summarise(_index(), samples)

    assert (found.member_to_centroid.count, found.other_members_to_centroid.count) == (
        4,
        4,
    )
    assert found.near_to_centroid.p50 is None
    own, other = found.member_to_centroid.p5, found.other_members_to_centroid.p95
    assert own is not None and other is not None and own > other

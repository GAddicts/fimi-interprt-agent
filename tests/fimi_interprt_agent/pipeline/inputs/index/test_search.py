"""Nearest search ranks by cosine, filters by cluster and breaks ties by id."""

import numpy as np
import pytest

from fimi_interprt_agent.pipeline.inputs.index import search


def _index() -> search.MessageIndex:
    return search.build(
        ["a", "b", "c", "d"],
        np.array([[1, 0], [2, 1], [0, 3], [-1, 0]], dtype=np.float32),
        ["x", "x", "y", None],
    )


def test_nearest_returns_ids_by_descending_similarity():
    found = search.nearest(_index(), np.array([5.0, 0.0]), 3)

    assert [n.id for n in found] == ["a", "b", "c"]
    assert found[0].similarity == pytest.approx(1.0)


def test_nearest_returns_fewer_when_candidates_run_out():
    assert len(search.nearest(_index(), np.array([1.0, 0.0]), 10)) == 4


def test_within_keeps_only_members_of_the_cluster():
    found = search.nearest(_index(), np.array([1.0, 0.0]), 4, within="y")

    assert [n.id for n in found] == ["c"]


def test_outside_drops_members_of_the_cluster():
    found = search.nearest(_index(), np.array([1.0, 0.0]), 4, outside="x")

    assert [n.id for n in found] == ["c", "d"]


def test_unknown_cluster_raises_key_error():
    with pytest.raises(KeyError):
        search.nearest(_index(), np.array([1.0, 0.0]), 1, within="nope")


def test_equal_similarities_come_back_ordered_by_id():
    index = search.build(
        ["z", "m", "a", "far"],
        np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float32),
        [None] * 4,
    )

    found = search.nearest(index, np.array([1.0, 0.0]), 2)

    assert [n.id for n in found] == ["a", "m"]


def test_centroid_is_the_normalised_mean_of_the_cluster():
    index = search.build(
        ["a", "b"], np.array([[1, 0], [0, 1]], dtype=np.float32), ["x", "x"]
    )

    assert search.centroid(index, "x") == pytest.approx([2**-0.5, 2**-0.5])


def test_members_are_sorted_by_id_and_unknown_cluster_raises():
    index = _index()

    assert search.members(index, "x") == ("a", "b")
    with pytest.raises(KeyError):
        search.members(index, "nope")


def test_vector_is_unit_length_and_unknown_id_raises():
    index = _index()

    assert np.linalg.norm(search.vector(index, "b")) == pytest.approx(1.0)
    with pytest.raises(KeyError):
        search.vector(index, "nope")


def test_zero_vector_is_refused():
    with pytest.raises(ValueError, match="zero"):
        search.build(["a"], np.zeros((1, 2), dtype=np.float32), [None])


def test_mismatched_shapes_are_refused():
    with pytest.raises(ValueError, match="equal length"):
        search.build(["a", "b"], np.ones((1, 2), dtype=np.float32), [None, None])


def test_repeated_ids_are_refused():
    with pytest.raises(ValueError, match="unique"):
        search.build(["a", "a"], np.ones((2, 2), dtype=np.float32), [None, None])

"""The naming stage forms scopes with neighbours, refuses one with nothing to read."""

import numpy as np
import pytest

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.steps.naming import stage
from fimi_interprt_agent.pipeline.steps.naming.steps import NamingConfig, Placements
from fimi_interprt_agent.pipeline.steps.sampling.sets import SamplingConfig
from fimi_interprt_agent.pipeline.steps.support.steps import SupportConfig, Unit

IDS = [f"{c}{i}" for c in "abc" for i in range(3)]
TEXTS = {i: f"text {i}" for i in [*IDS, "x0"]}
# Clusters a and b point one way, c the other.
VECTORS = np.array(
    [[1.0, 0.1 * i] for i in range(6)] + [[-1.0, 0.1 * i] for i in range(3)]
)
INDEX = search.build(IDS, VECTORS, [i[0] for i in IDS])


def _prepare(placements) -> stage.Prepared:
    return stage.prepare(
        INDEX,
        TEXTS,
        ["a", "b", "c"],
        placements=placements,
        sampling=SamplingConfig(),
        naming=NamingConfig(),
        support=SupportConfig(scope_neighbours=1),
        seed=0,
    )


def test_a_topics_clusters_get_their_nearest_neighbours_and_its_texts_in_no_cluster():
    unclustered = (Unit("x0", ("x0",)),)
    placements = Placements(
        topics=dict.fromkeys("abc", "t"),
        on_topic=frozenset(IDS),
        unclustered={"t": unclustered},
    )

    (scope,) = _prepare(placements).scopes

    assert [(c.cluster_id, c.neighbours) for c in scope.clusters] == [
        ("a", ("b",)),
        ("b", ("a",)),
        ("c", ("b",)),
    ]
    assert scope.unclustered == unclustered


def test_scopes_with_no_member_to_read_are_refused():
    placements = Placements(topics=dict.fromkeys("abc", "t"), on_topic=frozenset())

    with pytest.raises(DataError, match="no cluster named has a member"):
        _prepare(placements)

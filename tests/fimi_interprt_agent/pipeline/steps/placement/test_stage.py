"""The placement stage draws the families of each cluster and of texts in none."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.manifests.schema import Manifest
from fimi_interprt_agent.pipeline.steps.placement import stage
from fimi_interprt_agent.pipeline.steps.placement.steps import PlacementConfig
from fimi_interprt_agent.pipeline.steps.sampling.sets import SamplingConfig

IDS = ["a0", "a1", "a2", "x0", "x1"]
CLUSTERS = ["a", "a", "a", None, None]
TEXTS = {i: f"text {i}" for i in IDS} | {"x1": "Text  x0"}


def _manifest(folder) -> Manifest:
    pq.write_table(
        pa.table({"id": IDS, "cluster_id": pa.array(CLUSTERS, pa.string())}),
        folder / "messages.parquet",
    )
    return Manifest.model_validate(
        {
            "version": 1,
            "run_id": "r",
            "messages": {
                "path": folder / "messages.parquet",
                "id_column": "id",
                "text_column": "text",
                "cluster_column": "cluster_id",
            },
            "clusters": {"path": folder / "c.parquet", "id_column": "id"},
            "embeddings": {"path": folder / "e.npz", "model": "m", "revision": "r"},
        }
    )


def _prepare(folder, *, read_unclustered: bool) -> stage.Prepared:
    vectors = np.random.default_rng(0).normal(size=(len(IDS), 4))
    index = search.build(IDS, vectors, CLUSTERS)
    return stage.prepare(
        _manifest(folder),
        index,
        TEXTS,
        ["a"],
        sampling=SamplingConfig(),
        placement=PlacementConfig(messages_per_cluster=2),
        seed=0,
        read_unclustered=read_unclustered,
    )


def test_messages_in_no_cluster_are_read_as_families_of_equal_texts(tmp_path):
    prepared = _prepare(tmp_path, read_unclustered=True)

    assert [f.members for f in prepared.families[None]] == [("x0", "x1")]
    assert (len(prepared.samples["a"]), len(prepared.families["a"])) == (2, 3)


def test_without_read_unclustered_only_clusters_are_read(tmp_path):
    prepared = _prepare(tmp_path, read_unclustered=False)

    assert list(prepared.families) == ["a"]

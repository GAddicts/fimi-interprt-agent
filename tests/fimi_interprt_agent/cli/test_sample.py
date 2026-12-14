"""`sample` refuses a run without clusters before it starts a run directory."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hydra import compose, initialize_config_dir

from fimi_interprt_agent import paths
from fimi_interprt_agent.cli import sample
from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.inputs.manifests.schema import (
    ClustersPart,
    EmbeddingsPart,
    Manifest,
    MessagesPart,
)


def test_run_without_clusters_exits_with_data_error(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    messages = tmp_path / "messages.parquet"
    pq.write_table(
        pa.table(
            {"id": ["m1"], "text": ["hi"], "cluster_id": pa.array([None], pa.string())}
        ),
        messages,
    )
    pq.write_table(pa.table({"id": pa.array([], pa.string())}), tmp_path / "c.parquet")
    np.savez(tmp_path / "e.npz", ids=np.array(["m1"]), vectors=np.ones((1, 2)))
    manifest = Manifest(
        version=1,
        run_id="r",
        messages=MessagesPart(
            path=messages,
            id_column="id",
            text_column="text",
            cluster_column="cluster_id",
        ),
        clusters=ClustersPart(path=tmp_path / "c.parquet", id_column="id"),
        embeddings=EmbeddingsPart(path=tmp_path / "e.npz", model="m", revision="r"),
    )
    loading.write(manifest, tmp_path / "manifest.json")
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(
            config_name="sample",
            overrides=[f"manifest={tmp_path / 'manifest.json'}", f"root={tmp_path}"],
        )

    with pytest.raises(SystemExit) as caught:
        sample.main(cfg)

    assert caught.value.code == 3
    assert not (tmp_path / "runs").exists()

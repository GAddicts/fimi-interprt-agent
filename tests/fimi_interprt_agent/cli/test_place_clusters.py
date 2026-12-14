"""`place-clusters` places every cluster of a manifest and reads all its members."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from hydra import compose, initialize_config_dir

from fimi_interprt_agent import paths
from fimi_interprt_agent.cli import place_clusters
from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.inputs.manifests.schema import (
    ClustersPart,
    EmbeddingsPart,
    Manifest,
    MessagesPart,
)

SIZES = {"a": 12, "b": 1}
TAXONOMY = """\
topics:
  - {id: mob, name: Mobilization, definition: coercive recruitment}
  - {id: esc, name: Escalation, definition: escalating Ukraine}
noise:
  - {id: sports, definition: match reports}
"""


def _write_manifest(folder):
    ids = [f"{c}{i}" for c, n in SIZES.items() for i in range(n)]
    clusters = [c for c, n in SIZES.items() for _ in range(n)]
    pq.write_table(
        pa.table(
            {"id": ids, "text": [f"text of {i}" for i in ids], "cluster_id": clusters}
        ),
        folder / "messages.parquet",
    )
    pq.write_table(pa.table({"id": list(SIZES)}), folder / "clusters.parquet")
    vectors = np.random.default_rng(0).normal(size=(len(ids), 8))
    np.savez(folder / "embeddings.npz", ids=np.array(ids), vectors=vectors)
    manifest = Manifest(
        version=1,
        run_id="r",
        messages=MessagesPart(
            path=folder / "messages.parquet",
            id_column="id",
            text_column="text",
            cluster_column="cluster_id",
        ),
        clusters=ClustersPart(path=folder / "clusters.parquet", id_column="id"),
        embeddings=EmbeddingsPart(
            path=folder / "embeddings.npz", model="m", revision="r"
        ),
    )
    loading.write(manifest, folder / "manifest.json")


def test_place_clusters_runs_without_system_two_and_writes_one_row_per_cluster(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    _write_manifest(tmp_path)
    (tmp_path / "taxonomy.yaml").write_text(TAXONOMY, encoding="utf-8")
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(
            config_name="place_clusters",
            overrides=[
                f"manifest={tmp_path / 'manifest.json'}",
                f"root={tmp_path}",
                f"taxonomy={tmp_path / 'taxonomy.yaml'}",
                "run_name=trial",
                "decider@system_two=haiku",
                "system_one.answer=esc",
                "placement.messages_per_cluster=4",
                "placement.min_on_topic_texts=1",
                "sampling.min_families=2",
                "sampling.three_sets_min=10",
                "sampling.held_back_min=2",
                "sampling.held_back_max=3",
                "sampling.far_size=4",
                "sampling.near_size=2",
            ],
        )

    place_clusters.main(cfg)

    run_dir = tmp_path / "runs" / "trial"
    rows = pq.read_table(run_dir / "placements.parquet").to_pylist()
    assert [(r["cluster_id"], r["outcome"], r["topic"]) for r in rows] == [
        ("a", "placed", "esc"),
        ("b", "placed", "esc"),
    ]
    assert [r["messages"] for r in rows] == [4, 1]
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert (summary["clusters"]["placed"], summary["system_one_only_share"]) == (2, 1)
    topics = pq.read_table(run_dir / "message_topics.parquet").to_pylist()
    assert (len(topics), all(t["on_topic"] for t in topics)) == (13, True)
    out = capsys.readouterr().out
    assert ("2 clusters: 2 placed" in out, "decisions per second" in out) == (
        True,
        True,
    )
    assert "unsure clusters: 0" in out

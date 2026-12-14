"""`name-clusters` proposes, assigns and selects over a manifest with free kinds."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hydra import compose, initialize_config_dir

from fimi_interprt_agent import paths
from fimi_interprt_agent.cli import name_clusters
from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.inputs.manifests.schema import (
    ClustersPart,
    EmbeddingsPart,
    Manifest,
    MessagesPart,
)

SIZES = {"a": 12, "b": 5, "c": 1}
UNCLUSTERED = ["u0", "u1", "u2"]


def _write_manifest(folder):
    ids = [f"{c}{i}" for c, n in SIZES.items() for i in range(n)] + UNCLUSTERED
    clusters = [c for c, n in SIZES.items() for _ in range(n)] + [None] * 3
    pq.write_table(
        pa.table(
            {
                "id": ids,
                "text": [f"text of {i}" for i in ids],
                "cluster_id": clusters,
                "source": [f"s{len(i) % 2}" for i in ids],
            }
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
            source_column="source",
        ),
        clusters=ClustersPart(path=folder / "clusters.parquet", id_column="id"),
        embeddings=EmbeddingsPart(
            path=folder / "embeddings.npz", model="m", revision="r"
        ),
    )
    loading.write(manifest, folder / "manifest.json")


def _write_placements(folder):
    folder.mkdir()
    pq.write_table(
        pa.table(
            {
                "cluster_id": ["a", "b", "c"],
                "outcome": ["placed", "placed", "other"],
                "topic": ["t1", "t1", None],
            }
        ),
        folder / "placements.parquet",
    )
    on_topic = [f"a{i}" for i in range(6)] + ["b0", "b1"]
    # Messages `u0` and `u1` are one family on topic t1; `u2` is off topic.
    pq.write_table(
        pa.table(
            {
                "cluster_id": [m[0] for m in on_topic] + [None] * 3,
                "message_id": [*on_topic, *UNCLUSTERED],
                "representative_id": [*on_topic, "u0", "u0", "u2"],
                "topic": ["t1"] * (len(on_topic) + 3),
                "on_topic": [True] * (len(on_topic) + 2) + [False],
            }
        ),
        folder / "message_topics.parquet",
    )


def _run(tmp_path, monkeypatch, *overrides):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    _write_manifest(tmp_path)
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(
            config_name="name_clusters",
            overrides=[
                f"manifest={tmp_path / 'manifest.json'}",
                f"root={tmp_path}",
                "run_name=trial",
                "sampling.min_families=2",
                "sampling.three_sets_min=10",
                "sampling.held_back_min=2",
                "sampling.held_back_max=3",
                "sampling.far_size=4",
                "sampling.near_size=2",
                *overrides,
            ],
        )
    name_clusters.main(cfg)
    return tmp_path / "runs" / "trial"


def test_without_placements_every_cluster_is_its_own_scope(
    tmp_path, monkeypatch, capsys
):
    run_dir = _run(tmp_path, monkeypatch)

    clusters = pq.read_table(run_dir / "clusters.parquet").to_pylist()
    assert [(r["cluster_id"], r["scope"], r["families_read"]) for r in clusters] == [
        ("a", "a", 12),
        ("b", "b", 5),
        ("c", "c", 1),
    ]
    narratives = pq.read_table(run_dir / "narratives.parquet").to_pylist()
    # The constant decider says every text states every narrative.
    assert {(n["cluster_id"], n["status"]) for n in narratives} >= {
        ("a", "review"),
        ("b", "review"),
    }
    # Ids of cluster a have two lengths, so two sources; those of b one.
    assert sorted((n["cluster_id"], n["sources"]) for n in narratives) == [
        ("a", 2),
        ("b", 1),
    ]
    trace = (run_dir / "trace.jsonl").read_text("utf-8")
    assert "text of" not in trace
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert summary["scopes"] == 3
    assert "3 scopes" in capsys.readouterr().out


def test_with_placements_a_topics_clusters_share_one_scope_of_on_topic_members(
    tmp_path, monkeypatch
):
    _write_placements(tmp_path / "placed")

    run_dir = _run(tmp_path, monkeypatch, f"placements_dir={tmp_path / 'placed'}")

    clusters = pq.read_table(run_dir / "clusters.parquet").to_pylist()
    assert [(r["cluster_id"], r["scope"], r["families_read"]) for r in clusters] == [
        ("a", "t1", 6),
        ("b", "t1", 2),
        ("c", None, 0),
    ]
    assignments = pq.read_table(run_dir / "assignments.parquet")
    assert set(assignments.column("message_id").to_pylist()) == {
        *(f"a{i}" for i in range(6)),
        "b0",
        "b1",
    }


def test_texts_in_no_cluster_are_compared_with_selected_narratives_only(
    tmp_path, monkeypatch
):
    _write_placements(tmp_path / "placed")

    run_dir = _run(
        tmp_path,
        monkeypatch,
        f"placements_dir={tmp_path / 'placed'}",
        "support.generic_share=1.0",
    )

    narratives = pq.read_table(run_dir / "narratives.parquet").to_pylist()
    selected = {n["id"] for n in narratives if n["status"] == "selected"}
    assert selected
    rows = pq.read_table(run_dir / "assignments.parquet").to_pylist()
    outside = [r for r in rows if not r["in_cluster"]]
    assert {r["narrative_id"] for r in outside} == selected
    assert {r["message_id"] for r in outside} == {"u0", "u1"}
    # The constant decider says u0's family states every selected narrative.
    assert {n["unclustered"] for n in narratives if n["id"] in selected} == {1}


def test_texts_in_no_cluster_are_reported_apart_from_cluster_coverage(
    tmp_path, monkeypatch
):
    _write_placements(tmp_path / "placed")

    run_dir = _run(
        tmp_path,
        monkeypatch,
        f"placements_dir={tmp_path / 'placed'}",
        "support.generic_share=1.0",
    )

    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert (summary["unclustered_read"], summary["unclustered_coverage"]) == (1, 1.0)
    clusters = pq.read_table(run_dir / "clusters.parquet").to_pylist()
    assert [r["families_covered"] for r in clusters] == [6, 2, 0]


def test_without_placements_texts_in_no_cluster_are_not_read(tmp_path, monkeypatch):
    run_dir = _run(tmp_path, monkeypatch)

    rows = pq.read_table(run_dir / "assignments.parquet").to_pylist()
    assert all(r["in_cluster"] for r in rows)
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert summary["unclustered_read"] == 0


def test_a_run_above_max_decisions_is_refused_before_it_starts(
    tmp_path, monkeypatch, capsys
):
    with pytest.raises(SystemExit) as exit_info:
        _run(tmp_path, monkeypatch, "support.max_decisions=10")

    assert exit_info.value.code == 2
    assert "support.max_decisions" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()

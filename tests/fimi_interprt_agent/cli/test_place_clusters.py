"""`place-clusters` places every cluster of a manifest and reads all its members."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from attrs import define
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
from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    DeciderFactory,
    Decision,
    DecisionFailed,
    Question,
)

SIZES = {"a": 12, "b": 1}
# Messages in no cluster: x0 and x1 share a text, so one family stands for both.
UNCLUSTERED = {"x0": "same words", "x1": "Same  words", "x2": "other words"}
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
    texts = [f"text of {i}" for i in ids] + list(UNCLUSTERED.values())
    ids += list(UNCLUSTERED)
    clusters += [None] * len(UNCLUSTERED)
    pq.write_table(
        pa.table({"id": ids, "text": texts, "cluster_id": clusters}),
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


def _run(tmp_path, monkeypatch, *overrides):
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
                *overrides,
            ],
        )
    place_clusters.main(cfg)
    return tmp_path / "runs"


def test_place_clusters_runs_without_system_two_and_writes_one_row_per_cluster(
    tmp_path, monkeypatch, capsys
):
    _run(tmp_path, monkeypatch, "run_name=trial", "read_unclustered=false")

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


def test_messages_in_no_cluster_get_topics_with_a_null_cluster_id(
    tmp_path, monkeypatch, capsys
):
    runs_dir = _run(tmp_path, monkeypatch, "run_name=trial")

    topics = pq.read_table(runs_dir / "trial" / "message_topics.parquet").to_pylist()
    outside = [t for t in topics if t["cluster_id"] is None]
    assert [(t["message_id"], t["representative_id"]) for t in outside] == [
        ("x0", "x0"),
        ("x1", "x0"),
        ("x2", "x2"),
    ]
    assert {t["topic"] for t in outside} == {"esc"}
    summary = json.loads((runs_dir / "trial" / "summary.json").read_text("utf-8"))
    assert (summary["unclustered_read"], summary["members_read"]) == (3, 13)
    assert "messages in no cluster: 3 answered" in capsys.readouterr().out


def test_messages_in_no_cluster_never_change_a_placement(tmp_path, monkeypatch):
    runs_dir = _run(tmp_path, monkeypatch, "run_name=with")
    _run(tmp_path, monkeypatch, "run_name=without", "read_unclustered=false")

    with_rows = pq.read_table(runs_dir / "with" / "placements.parquet")
    without_rows = pq.read_table(runs_dir / "without" / "placements.parquet")
    assert with_rows.drop(["elapsed_s"]).equals(without_rows.drop(["elapsed_s"]))


@define
class FlakyDecider(Decider[DeciderConfig]):
    """Decider that answers about the first member and fails about every other text."""

    def decide(self, state: str, question: Question) -> Decision:
        if state != "text of a0":
            raise DecisionFailed("ReadTimeout: timed out")
        probabilities = {name: float(name == "esc") for name in question.answers}
        return Decision("esc", probabilities, 1.0, input_tokens=1, output_tokens=1)


def test_a_run_above_the_failed_share_stops_and_writes_no_tables(
    tmp_path, monkeypatch, capsys
):
    flaky = FlakyDecider(DeciderConfig(kind="flaky"))
    monkeypatch.setattr(DeciderFactory, "from_config", lambda config: flaky)

    with pytest.raises(SystemExit) as exit_info:
        _run(tmp_path, monkeypatch, "run_name=trial")

    assert exit_info.value.code == 4
    assert "14 of 15 System 1 decisions failed" in capsys.readouterr().err
    assert not (tmp_path / "runs" / "trial" / "placements.parquet").exists()

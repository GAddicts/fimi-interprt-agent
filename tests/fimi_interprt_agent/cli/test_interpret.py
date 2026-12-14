"""`interpret` places, names, quotes and summarises, or reuses runs."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from attrs import define
from hydra import compose, initialize_config_dir

from fimi_interprt_agent import paths
from fimi_interprt_agent.cli import interpret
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
    Decision,
    Question,
)

SIZES = {"a": 8, "b": 4}
TAXONOMY = """\
topics:
  - {id: prices, name: Prices, definition: what things cost}
  - {id: weather, name: Weather, definition: rain and sun}
noise:
  - {id: sports, definition: match reports}
"""
REPLY = (
    '[{narratives:["Bread prices rose sharply in the town this month."],'
    'summary:"The texts state that bread prices rose in 2026."}]'
)


@define
class TopicDecider(Decider[DeciderConfig]):
    """System 1 that puts every text on `prices` and says it states every narrative."""

    def decide(self, state: str, question: Question) -> Decision:
        answer = "prices" if "prices" in question.answers else "states"
        probabilities = {n: 0.9 if n == answer else 0.0 for n in question.answers}
        return Decision(answer, probabilities, 0.9, input_tokens=1, output_tokens=1)


class FakeDeciderFactory:
    """Factory that builds a `TopicDecider` whatever the config."""

    @staticmethod
    def from_config(config: object) -> TopicDecider:
        return TopicDecider(DeciderConfig(kind="topic"))


def _write_manifest(folder):
    ids = [f"{c}{i}" for c, n in SIZES.items() for i in range(n)]
    pq.write_table(
        pa.table(
            {
                "id": ids,
                "text": [f"Bread prices rose in 2026. Note {i}." for i in ids],
                "cluster_id": [c for c, n in SIZES.items() for _ in range(n)],
                "source": [f"s{n % 3}" for n in range(len(ids))],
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


def _run(tmp_path, monkeypatch, name, *overrides):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(interpret, "DeciderFactory", FakeDeciderFactory)
    if not (tmp_path / "manifest.json").exists():
        _write_manifest(tmp_path)
        (tmp_path / "taxonomy.yaml").write_text(TAXONOMY, encoding="utf-8")
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(
            config_name="interpret",
            overrides=[
                f"manifest={tmp_path / 'manifest.json'}",
                f"root={tmp_path}",
                f"taxonomy={tmp_path / 'taxonomy.yaml'}",
                f"run_name={name}",
                f"writer.replies={REPLY}",
                "placement.min_on_topic_texts=1",
                "sampling.min_families=2",
                "sampling.three_sets_min=10",
                "sampling.held_back_min=2",
                "sampling.held_back_max=3",
                "sampling.far_size=2",
                "sampling.near_size=2",
                "naming.rounds=1",
                "support.generic_share=1",
                *overrides,
            ],
        )
    interpret.main(cfg)
    return tmp_path / "runs" / name


def test_a_full_run_writes_every_table_with_quotes_that_slice_back(
    tmp_path, monkeypatch, capsys
):
    run_dir = _run(tmp_path, monkeypatch, "full")

    names = {p.name for p in run_dir.iterdir()}
    assert names >= {
        "placements.parquet",
        "message_topics.parquet",
        "narratives.parquet",
        "assignments.parquet",
        "evidence.parquet",
        "clusters.parquet",
        "trace.jsonl",
        "summary.json",
    }
    narratives = pq.read_table(run_dir / "narratives.parquet").to_pylist()
    assert [
        (n["status"], n["evidence_status"], n["quotes"], n["summary_status"])
        for n in narratives
    ] == [("selected", "ok", 3, "ok"), ("redundant", None, None, None)]
    messages = pq.read_table(tmp_path / "messages.parquet").to_pydict()
    texts = dict(zip(messages["id"], messages["text"], strict=True))
    quotes = pq.read_table(run_dir / "evidence.parquet").to_pylist()
    assert all(
        texts[q["message_id"]][q["start"] : q["end"]] == q["quote"] for q in quotes
    )
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert list(summary) == ["placement", "naming", "evidence", "summary"]
    assert summary["summary"]["writer_calls"] == 1
    trace = (run_dir / "trace.jsonl").read_text("utf-8")
    assert "Note a0" not in trace
    assert "1 ok" in capsys.readouterr().out


def test_narratives_dir_reuses_a_naming_run_and_only_quotes_and_summarises(
    tmp_path, monkeypatch, capsys
):
    first = _run(tmp_path, monkeypatch, "first")
    capsys.readouterr()

    run_dir = _run(tmp_path, monkeypatch, "second", f"narratives_dir={first}")

    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert (summary["placement"], summary["naming"]) == (
        {"reused_from": str(first)},
        {"reused_from": str(first)},
    )
    trace = (run_dir / "trace.jsonl").read_text("utf-8").splitlines()
    assert sum(json.loads(line).get("step") == "summary" for line in trace) == 1
    assert (run_dir / "placements.parquet").is_file()
    assert "placement: reused" in capsys.readouterr().out


def test_placements_dir_reuses_placements_and_names_again(tmp_path, monkeypatch):
    first = _run(tmp_path, monkeypatch, "first")

    run_dir = _run(tmp_path, monkeypatch, "second", f"placements_dir={first}")

    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert (summary["placement"], "reused_from" in summary["naming"]) == (
        {"reused_from": str(first)},
        False,
    )
    assert pq.read_table(run_dir / "clusters.parquet").num_rows == 2

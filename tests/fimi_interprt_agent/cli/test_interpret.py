"""`interpret` places, names, quotes and summarises, or reuses runs."""

import json
from typing import ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from attrs import define, field
from hydra import compose, initialize_config_dir

from fimi_interprt_agent import paths
from fimi_interprt_agent.cli import interpret, name_clusters, place_clusters
from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.inputs.manifests.schema import (
    ChunksPart,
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
UNCLUSTERED = ["x0", "x1"]
TAXONOMY = """\
topics:
  - {id: prices, name: Prices, definition: what things cost}
  - {id: weather, name: Weather, definition: rain and sun}
noise:
  - {id: sports, definition: match reports}
"""
REPLY = (
    '[{narratives:["Bread prices rose sharply in the town this month."],'
    'summary:"Bread prices rose in 2026."}]'
)


@define
class TopicDecider(Decider[DeciderConfig]):
    """System 1 that puts every text on `prices` and says it states every narrative."""

    kind: ClassVar[str] = "topic"

    def decide(self, state: str, question: Question) -> Decision:
        answer = "prices" if "prices" in question.answers else "states"
        probabilities = {n: 0.9 if n == answer else 0.0 for n in question.answers}
        return Decision(answer, probabilities, 0.9, input_tokens=1, output_tokens=1)


@define
class ClusterADecider(Decider[DeciderConfig]):
    """System 2 that says only texts of cluster a state; it keeps what it read."""

    kind: ClassVar[str] = "cluster_a"
    read: list[str] = field(factory=list)

    def decide(self, state: str, question: Question) -> Decision:
        self.read.append(state)
        answer = "states" if "Note a" in state else "unrelated"
        probabilities = {n: float(n == answer) for n in question.answers}
        return Decision(answer, probabilities, 1.0, input_tokens=3, output_tokens=2)


SYSTEM_TWO = ClusterADecider(DeciderConfig(kind="cluster_a"))


class FakeDeciderFactory:
    """Factory that builds a `TopicDecider`, or `SYSTEM_TWO` for answer=unrelated."""

    @staticmethod
    def from_config(config: object) -> TopicDecider | ClusterADecider:
        if getattr(config, "answer", None) == "unrelated":
            return SYSTEM_TWO
        return TopicDecider(DeciderConfig(kind="topic"))


def _write_manifest(folder):
    ids = [f"{c}{i}" for c, n in SIZES.items() for i in range(n)] + UNCLUSTERED
    clusters = [c for c, n in SIZES.items() for _ in range(n)]
    pq.write_table(
        pa.table(
            {
                "id": ids,
                "text": [f"Bread prices rose in 2026. Note {i}." for i in ids],
                "cluster_id": clusters + [None] * len(UNCLUSTERED),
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


PLACEMENT = "placement.min_on_topic_texts=1"
SHARED = [
    "sampling.min_families=2",
    "sampling.three_sets_min=10",
    "sampling.held_back_min=2",
    "sampling.held_back_max=3",
    "sampling.far_size=2",
    "sampling.near_size=2",
]
NAMING = ["naming.rounds=1", "support.generic_share=1", f"writer.replies={REPLY}"]


def _compose(tmp_path, monkeypatch, config_name, *overrides):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    for module in (interpret, place_clusters, name_clusters):
        monkeypatch.setattr(module, "DeciderFactory", FakeDeciderFactory)
    if not (tmp_path / "manifest.json").exists():
        _write_manifest(tmp_path)
        (tmp_path / "taxonomy.yaml").write_text(TAXONOMY, encoding="utf-8")
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        return compose(
            config_name=config_name,
            overrides=[
                f"manifest={tmp_path / 'manifest.json'}",
                f"root={tmp_path}",
                *overrides,
            ],
        )


def _run(tmp_path, monkeypatch, name, *overrides):
    interpret.main(
        _compose(
            tmp_path,
            monkeypatch,
            "interpret",
            f"taxonomy={tmp_path / 'taxonomy.yaml'}",
            f"run_name={name}",
            PLACEMENT,
            *SHARED,
            *NAMING,
            *overrides,
        )
    )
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


def _rows(path, drop=()):
    table = pq.read_table(path)
    return table.drop([c for c in drop if c in table.column_names]).to_pylist()


def test_interpret_writes_the_tables_of_place_then_name_clusters(tmp_path, monkeypatch):
    run_dir = _run(tmp_path, monkeypatch, "together")
    place_clusters.main(
        _compose(
            tmp_path,
            monkeypatch,
            "place_clusters",
            f"taxonomy={tmp_path / 'taxonomy.yaml'}",
            "run_name=placed",
            PLACEMENT,
            *SHARED,
        )
    )
    name_clusters.main(
        _compose(
            tmp_path,
            monkeypatch,
            "name_clusters",
            f"placements_dir={tmp_path / 'runs' / 'placed'}",
            "writer=scripted",
            "run_name=named",
            *SHARED,
            *NAMING,
        )
    )

    placed, named = tmp_path / "runs" / "placed", tmp_path / "runs" / "named"
    timing = ("elapsed_s",)
    assert _rows(run_dir / "placements.parquet", timing) == _rows(
        placed / "placements.parquet", timing
    )
    topics = _rows(run_dir / "message_topics.parquet")
    assert topics == _rows(placed / "message_topics.parquet")
    assert {t["message_id"] for t in topics if t["cluster_id"] is None} == {"x0", "x1"}
    for table in ("assignments.parquet", "clusters.parquet"):
        assert _rows(run_dir / table) == _rows(named / table)
    columns = pq.read_schema(named / "narratives.parquet").names
    together = pq.read_table(run_dir / "narratives.parquet", columns=columns)
    assert together.to_pylist() == _rows(named / "narratives.parquet")
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    alone = json.loads((named / "summary.json").read_text("utf-8"))
    assert summary["naming"]["decisions_by_stage"] == alone["decisions_by_stage"]
    assert summary["naming"]["unclustered_read"] == alone["unclustered_read"] == 2


CONFIRM = [
    "support.confirm=true",
    "decider@system_two=constant",
    "system_two.answer=unrelated",
]


def test_narratives_dir_with_confirm_confirms_a_stored_run_and_quotes_only_confirmed(
    tmp_path, monkeypatch, capsys
):
    first = _run(tmp_path, monkeypatch, "first")
    SYSTEM_TWO.read.clear()

    run_dir = _run(
        tmp_path, monkeypatch, "confirmed", f"narratives_dir={first}", *CONFIRM
    )

    narratives = pq.read_table(run_dir / "narratives.parquet").to_pylist()
    selected, redundant = narratives
    # The first check, then one call per supporting family of the selected one.
    assert len(SYSTEM_TWO.read) == 1 + selected["families"]
    assert (redundant["families_confirmed"], redundant["status"]) == (
        None,
        "redundant",
    )
    assert (selected["families_confirmed"], selected["status"]) == (8, "selected")
    rows = pq.read_table(run_dir / "assignments.parquet").to_pylist()
    assert {r["confirmed"] for r in rows if r["narrative_id"] == selected["id"]} == {
        True,
        False,
    }
    quotes = pq.read_table(run_dir / "evidence.parquet").to_pylist()
    assert quotes and all(q["message_id"].startswith("a") for q in quotes)
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert list(summary) == ["placement", "naming", "confirm", "evidence", "summary"]
    assert summary["naming"] == {"reused_from": str(first)}
    assert summary["confirm"]["calls"]["confirmed"] == 8
    clusters = pq.read_table(run_dir / "clusters.parquet").to_pylist()
    assert [c["covered_share_confirmed"] for c in clusters] == [1.0, 0.0]
    assert "System 2 confirmed 8 of" in capsys.readouterr().out


def test_a_narrative_whose_confirmed_share_is_too_low_goes_to_review(
    tmp_path, monkeypatch
):
    run_dir = _run(
        tmp_path, monkeypatch, "strict", *CONFIRM, "support.min_confirmed_share=0.9"
    )

    narratives = pq.read_table(run_dir / "narratives.parquet").to_pylist()
    assert (narratives[0]["status"], narratives[0]["reason"]) == (
        "review",
        "unconfirmed",
    )
    assert narratives[0]["summary_status"] is None


def test_too_many_pairs_to_confirm_stop_the_run_after_the_naming_tables(
    tmp_path, monkeypatch
):
    SYSTEM_TWO.read.clear()

    with pytest.raises(SystemExit) as exit_info:
        _run(tmp_path, monkeypatch, "capped", *CONFIRM, "support.max_confirm_calls=1")

    run_dir = tmp_path / "runs" / "capped"
    assert exit_info.value.code == 2
    assert (run_dir / "narratives.parquet").is_file()
    assert "confirmed" not in pq.read_schema(run_dir / "assignments.parquet").names
    assert not (run_dir / "evidence.parquet").exists()
    # Only the first check of the models reached System 2.
    assert len(SYSTEM_TWO.read) == 1


def _write_chunks(folder):
    """Cut each message in two chunks and cluster them apart from the messages.

    Every message's first chunk repeats the same sentence; `k1` holds those of
    cluster a, `k2` their second chunks, `k3` both chunks of cluster b, and the
    chunks of the messages in no cluster are in none.
    """
    _write_manifest(folder)
    (folder / "taxonomy.yaml").write_text(TAXONOMY, encoding="utf-8")
    ids = [f"{c}{i}" for c, n in SIZES.items() for i in range(n)] + UNCLUSTERED
    rows = []
    for m in ids:
        cluster = {"a": ("k1", "k2"), "b": ("k3", "k3"), "x": (None, None)}[m[0]]
        rows.append((f"{m}-1", m, "Bread prices rose in 2026.", cluster[0]))
        rows.append((f"{m}-2", m, f"Note {m}.", cluster[1]))
    pq.write_table(
        pa.table(
            {
                "id": [r[0] for r in rows],
                "message_id": [r[1] for r in rows],
                "text": [r[2] for r in rows],
                "cluster": [r[3] for r in rows],
            }
        ),
        folder / "chunks.parquet",
    )
    vectors = np.random.default_rng(1).normal(size=(len(rows), 8))
    np.savez(
        folder / "chunk_embeddings.npz",
        ids=np.array([r[0] for r in rows]),
        vectors=vectors,
    )
    manifest = loading.read(folder / "manifest.json", root=folder)
    chunks = ChunksPart(
        path=folder / "chunks.parquet",
        id_column="id",
        parent_column="message_id",
        text_column="text",
        cluster_column="cluster",
        embeddings=EmbeddingsPart(
            path=folder / "chunk_embeddings.npz", model="m", revision="r"
        ),
    )
    loading.write(
        manifest.model_copy(update={"chunks": chunks}), folder / "manifest.json"
    )


CHUNKED = [
    "chunk_naming.enabled=true",
    "chunk_naming.exact_depth=4",
    "chunk_naming.exact_step=2",
    "chunk_naming.tail_window=2",
    "chunk_naming.tail_sample=2",
]


def test_chunk_naming_merges_counts_and_quotes_the_parent_messages(
    tmp_path, monkeypatch, capsys
):
    _write_chunks(tmp_path)

    run_dir = _run(tmp_path, monkeypatch, "chunked", *CHUNKED)

    names = {p.name for p in run_dir.iterdir()}
    assert names >= {
        "chunk_clusters.parquet",
        "chunk_candidates.parquet",
        "chunk_merge_pairs.parquet",
        "chunk_assignments.parquet",
        "narratives.parquet",
        "assignments.parquet",
        "evidence.parquet",
    }
    # Every cluster proposes the same sentence: one narrative, merged unasked.
    (narrative,) = pq.read_table(run_dir / "narratives.parquet").to_pylist()
    assert narrative["cluster_ids"] == ["k1", "k2", "k3"]
    assert (narrative["candidates"], narrative["merge_round"]) == (3, 1)
    # Every chunk states it, so it reads both steps to the depth, then the tail.
    assert narrative["read_depth"] == 4
    pairs = pq.read_table(run_dir / "chunk_merge_pairs.parquet").to_pylist()
    assert pairs and not any(p["asked"] for p in pairs)
    # System 1 and System 2 say every chunk states it: all 14 messages count.
    assert (narrative["status"], narrative["parents_exact"]) == ("selected", 14)
    assert (narrative["summary_status"], narrative["evidence_status"]) == ("ok", "ok")
    reads = pq.read_table(run_dir / "chunk_assignments.parquet").to_pylist()
    sampled = [r for r in reads if r["sampled"]]
    assert narrative["estimated"] and narrative["tail_answered"] == len(sampled) > 0
    assert narrative["chunks_total"] >= narrative["chunks_exact"]
    messages = pq.read_table(tmp_path / "messages.parquet").to_pydict()
    texts = dict(zip(messages["id"], messages["text"], strict=True))
    quotes = pq.read_table(run_dir / "evidence.parquet").to_pylist()
    assert quotes
    assert all(
        texts[q["message_id"]][q["start"] : q["end"]] == q["quote"] for q in quotes
    )
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert list(summary) == ["placement", "naming", "evidence", "summary"]
    assert (summary["naming"]["narratives"], summary["naming"]["not_located"]) == (1, 0)
    assert "chunk naming: 3 of 3 chunk clusters named" in capsys.readouterr().out


def test_chunk_naming_counts_only_the_parents_system_two_confirms(
    tmp_path, monkeypatch
):
    _write_chunks(tmp_path)
    SYSTEM_TWO.read.clear()

    run_dir = _run(
        tmp_path,
        monkeypatch,
        "confirmed",
        *CHUNKED,
        "decider@system_two=constant",
        "system_two.answer=unrelated",
    )

    (narrative,) = pq.read_table(run_dir / "narratives.parquet").to_pylist()
    # System 2 confirms only the chunks that read `Note a`.
    assert narrative["parents_exact"] == 8
    rows = pq.read_table(run_dir / "assignments.parquet").to_pylist()
    assert {r["message_id"] for r in rows} == {f"a{i}" for i in range(8)}
    assert all(r["confirmed"] for r in rows)
    quotes = pq.read_table(run_dir / "evidence.parquet").to_pylist()
    assert quotes and all(q["quote"].startswith("Note a") for q in quotes)


def test_chunk_naming_without_a_chunks_part_stops_before_any_call(
    tmp_path, monkeypatch, capsys
):
    with pytest.raises(SystemExit) as exit_info:
        _run(tmp_path, monkeypatch, "nochunks", "chunk_naming.enabled=true")

    assert exit_info.value.code == 2
    assert "no chunks part" in capsys.readouterr().err
    assert not (tmp_path / "runs" / "nochunks").exists()


def test_an_embedder_of_another_revision_than_the_chunks_is_refused_before_the_run(
    tmp_path, monkeypatch, capsys
):
    _write_chunks(tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        _run(
            tmp_path,
            monkeypatch,
            "revised",
            *CHUNKED,
            "embedder=openai_compatible",
            "embedder.model=m",
            "embedder.revision=other",
        )

    assert exit_info.value.code == 2
    assert "set embedder.revision to r" in capsys.readouterr().err
    assert not (tmp_path / "runs" / "revised").exists()


def test_a_confirmation_sample_scales_the_counts_and_quotes_only_confirmed_parents(
    tmp_path, monkeypatch
):
    _write_chunks(tmp_path)

    run_dir = _run(
        tmp_path, monkeypatch, "sampled", *CHUNKED, "chunk_naming.confirm_sample=3"
    )

    (narrative,) = pq.read_table(run_dir / "narratives.parquet").to_pylist()
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert summary["naming"]["confirm"]["pairs"] == 3
    assert (narrative["exact_estimated"], narrative["estimated"]) == (True, True)
    # Every chunk states it and System 2 confirms all it reads: the estimate
    # comes back to every message although few were read.
    assert narrative["parents_exact"] == pytest.approx(narrative["yes_parents"])
    assert narrative["confirmed_parents"] < narrative["yes_parents"]
    rows = pq.read_table(run_dir / "assignments.parquet").to_pylist()
    assert len(rows) == narrative["confirmed_parents"] == narrative["families"]
    reads = pq.read_table(run_dir / "chunk_assignments.parquet").to_pylist()
    assert sum(r["confirm_asked"] for r in reads) >= 3
    assert all(r["confirmed"] is None for r in reads if not r["confirm_asked"])

"""`import-stored-run` writes a manifest that `sample` draws sets from."""

import json
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from hydra import compose, initialize_config_dir

from fimi_interprt_agent import paths
from fimi_interprt_agent.cli import import_stored_run, sample

WORDS = [
    "army",
    "bread",
    "grain",
    "power",
    "winter",
    "border",
    "truce",
    "sanctions",
    "drones",
    "fuel",
]


def _write_stored_run(folder: Path, write_table: Callable[..., None]) -> None:
    members = [f"a{i}" for i in range(10)] + ["b0", "b1", "b2"]
    ids = [*members, "z0", "z1", "empty"]
    texts = [f"{WORDS[i]} news number {i}" for i in range(10)]
    texts += ["b zero", "b one", "b two", "loose zero", "loose one", "  "]
    write_table(
        folder,
        "etl",
        {
            "id": ids,
            "text": texts,
            "translated_text": [""] * len(ids),
            "source": ["tg"] * len(ids),
            "url": [""] * len(ids),
            "datetime": pa.array([None] * len(ids), pa.timestamp("us", tz="UTC")),
        },
    )
    write_table(
        folder,
        "etl2cluster",
        {
            "etl_id": members,
            "cluster_resume_id": ["ca"] * 10 + ["cb"] * 3,
            "proba": [0.9] * len(members),
            "is_selected": [False] * len(members),
        },
    )
    write_table(
        folder,
        "cluster_resume",
        {
            "id": ["ca", "cb"],
            "run_id": ["r", "r"],
            "cluster_id": [1, 2],
            "topic_code": ["T", "T"],
            "subtopic_code": ["T.1", "T.2"],
            "narrative": ["n1", "n2"],
            "summary": ["", ""],
        },
    )
    empty = pa.array([], pa.string())
    write_table(
        folder,
        "cluster_review",
        {
            "cluster_resume_id": empty,
            "topic_code": empty,
            "subtopic_code": empty,
            "narrative": empty,
        },
    )
    write_table(
        folder,
        "topics_subtopics",
        {
            "topic_code": ["T"],
            "topic_name": ["Topic"],
            "subtopic_code": ["T.1"],
            "subtopic_name": ["Sub"],
        },
    )


def _compose(name: str, overrides: list[str]):
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        return compose(config_name=name, overrides=overrides)


def test_imported_run_is_sampled_cluster_by_cluster(tmp_path, monkeypatch, write_table):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    db = tmp_path / "db"
    db.mkdir()
    _write_stored_run(db, write_table)

    import_stored_run.main(
        _compose(
            "import_stored_run",
            [f"stored_run_dir={db}", "run_name=imported", "embedder=hashing"],
        )
    )
    manifest = paths.RUNS_DIR / "imported" / "manifest.json"
    sample.main(
        _compose(
            "sample",
            [
                f"manifest={manifest}",
                f"root={tmp_path}",
                "run_name=sets",
                "sampling.near_size=2",
            ],
        )
    )

    messages = pq.read_table(manifest.parent / "messages.parquet").to_pylist()
    figures = json.loads((paths.RUNS_DIR / "sets" / "sampling.json").read_text("utf-8"))
    rows = pq.read_table(paths.RUNS_DIR / "sets" / "samples.parquet").to_pylist()
    confirm = [row["message_id"] for row in rows if row["set"] == "confirm"]
    near = [row["message_id"] for row in rows if row["set"] == "near"]
    assert (
        len(messages),
        {row["id"]: row["cluster_id"] for row in messages}["z0"],
        figures["clusters"],
        len(confirm),
        len(near),
    ) == (15, None, {"too_small": 1, "one_test_set": 1, "sampled": 0}, 5, 2)

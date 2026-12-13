"""`fimi-interprt-agent-compare-readers` writes verdicts, compared with earlier runs."""

import json
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pytest
from hydra import compose, initialize_config_dir

from fimi_interprt_agent import paths
from fimi_interprt_agent.cli import compare_readers


def _write_stored_run(folder: Path, write_table: Callable[..., None]) -> None:
    ids = [f"m{i}" for i in range(6)]
    write_table(
        folder,
        "etl",
        {
            "id": ids,
            "text": [f"text {i}" for i in range(6)],
            "translated_text": [""] * 6,
            "source": ["tg"] * 6,
            "url": [""] * 6,
            "datetime": pa.array([None] * 6, pa.timestamp("us", tz="UTC")),
        },
    )
    write_table(
        folder,
        "etl2cluster",
        {
            "etl_id": ids,
            "cluster_resume_id": ["c1"] * 3 + ["c2"] * 3,
            "proba": [0.9] * 6,
            "is_selected": [True] * 6,
        },
    )
    write_table(
        folder,
        "cluster_resume",
        {
            "id": ["c1", "c2"],
            "run_id": ["r", "r"],
            "cluster_id": [1, 2],
            "topic_code": ["T", "T"],
            "subtopic_code": ["T.1", "T.1"],
            "narrative": ["n1", "n2"],
            "summary": ["", ""],
        },
    )
    write_table(
        folder,
        "cluster_review",
        {
            "cluster_resume_id": pa.array([], pa.string()),
            "topic_code": pa.array([], pa.string()),
            "subtopic_code": pa.array([], pa.string()),
            "narrative": pa.array([], pa.string()),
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


def _run(db: Path, *overrides: str) -> None:
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(
            config_name="compare_readers",
            overrides=[f"stored_run_dir={db}", "outside_per_cluster=2", *overrides],
        )
    compare_readers.main(cfg)


@pytest.fixture
def db(tmp_path, monkeypatch, write_table):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    folder = tmp_path / "db"
    folder.mkdir()
    _write_stored_run(folder, write_table)
    return folder


def test_run_against_earlier_run_records_their_disagreement(db, capsys):
    _run(db, "run_name=states")
    _run(db, "run_name=unrelated", "decider.answer=unrelated", "against=[states]")

    runs_dir = paths.RUNS_DIR
    result = json.loads((runs_dir / "unrelated" / "agreement.json").read_text("utf-8"))
    assert result["summary"]["outside_answer_shares"] == {"unrelated": 1.0}
    assert (
        result["against"]["states"]["shared"],
        result["against"]["states"]["same_answer_share"],
    ) == (10, 0.0)
    assert "10 items (6 member, 4 outside)" in capsys.readouterr().out


def test_run_against_missing_run_exits_with_data_error(db):
    with pytest.raises(SystemExit) as caught:
        _run(db, "run_name=t", "against=[nowhere]")

    assert caught.value.code == 3
    assert not (paths.RUNS_DIR / "t").exists()

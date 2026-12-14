"""`match-narratives` asks System 1 about every narrative and message, in process."""

import json

import pyarrow.parquet as pq
import pytest
from hydra import compose, initialize_config_dir

from fimi_interprt_agent import paths
from fimi_interprt_agent.cli import match_narratives


def _run(tmp_path, monkeypatch, write_table, *overrides):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    write_table(tmp_path, "narratives", {"nid": ["n1", "n2"], "text": ["A.", "B."]})
    write_table(
        tmp_path, "messages", {"id": ["m1", "m2", "m3"], "body": ["x", "y", "z"]}
    )
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(
            config_name="match_narratives",
            overrides=[
                f"narratives={tmp_path / 'narratives.parquet'}",
                "narrative_id_column=nid",
                "sentence_column=text",
                f"messages={tmp_path / 'messages.parquet'}",
                "text_column=body",
                "run_name=trial",
                *overrides,
            ],
        )
    match_narratives.main(cfg)
    return tmp_path / "runs" / "trial"


def test_every_narrative_is_matched_against_every_message_up_to_the_limit(
    tmp_path, monkeypatch, write_table, capsys
):
    run_dir = _run(tmp_path, monkeypatch, write_table, "limit_messages=2")

    rows = pq.read_table(run_dir / "assignments.parquet").to_pylist()
    assert [(r["narrative_id"], r["message_id"], r["verdict"]) for r in rows] == [
        ("n1", "m1", "states"),
        ("n1", "m2", "states"),
        ("n2", "m1", "states"),
        ("n2", "m2", "states"),
    ]
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert (summary["decisions"], summary["supporting"]) == (4, {"n1": 2, "n2": 2})
    assert "2 narratives against 2 messages" in capsys.readouterr().out


def test_a_match_above_max_decisions_is_refused_before_it_starts(
    tmp_path, monkeypatch, write_table
):
    with pytest.raises(SystemExit) as exit_info:
        _run(tmp_path, monkeypatch, write_table, "support.max_decisions=5")

    assert exit_info.value.code == 2
    assert not (tmp_path / "runs").exists()


def test_with_pairs_only_the_listed_pairs_are_asked(
    tmp_path, monkeypatch, write_table, capsys
):
    write_table(
        tmp_path,
        "pairs",
        {"narrative_id": ["n2", "n1", "n2"], "message_id": ["m3", "m3", "m1"]},
    )

    run_dir = _run(
        tmp_path, monkeypatch, write_table, f"pairs={tmp_path / 'pairs.parquet'}"
    )

    rows = pq.read_table(run_dir / "assignments.parquet").to_pylist()
    assert sorted((r["narrative_id"], r["message_id"]) for r in rows) == [
        ("n1", "m3"),
        ("n2", "m1"),
        ("n2", "m3"),
    ]
    assert "2 narratives against 2 messages" in capsys.readouterr().out


def test_pairs_naming_an_unknown_narrative_are_refused(
    tmp_path, monkeypatch, write_table, capsys
):
    write_table(tmp_path, "pairs", {"narrative_id": ["n9"], "message_id": ["m1"]})

    with pytest.raises(SystemExit) as exit_info:
        _run(tmp_path, monkeypatch, write_table, f"pairs={tmp_path / 'pairs.parquet'}")

    assert exit_info.value.code == 3
    assert "such as n9" in capsys.readouterr().err


def test_pairs_naming_an_unknown_message_are_refused_when_every_message_is_read(
    tmp_path, monkeypatch, write_table
):
    write_table(tmp_path, "pairs", {"narrative_id": ["n1"], "message_id": ["m9"]})

    with pytest.raises(SystemExit) as exit_info:
        _run(tmp_path, monkeypatch, write_table, f"pairs={tmp_path / 'pairs.parquet'}")

    assert exit_info.value.code == 3


def test_pairs_of_messages_past_the_limit_are_dropped(
    tmp_path, monkeypatch, write_table
):
    write_table(
        tmp_path, "pairs", {"narrative_id": ["n1", "n1"], "message_id": ["m1", "m3"]}
    )

    run_dir = _run(
        tmp_path,
        monkeypatch,
        write_table,
        f"pairs={tmp_path / 'pairs.parquet'}",
        "limit_messages=2",
    )

    rows = pq.read_table(run_dir / "assignments.parquet").to_pylist()
    assert [(r["narrative_id"], r["message_id"]) for r in rows] == [("n1", "m1")]


def test_with_confirm_system_two_reads_again_the_pairs_that_state(
    tmp_path, monkeypatch, write_table, capsys
):
    run_dir = _run(
        tmp_path,
        monkeypatch,
        write_table,
        "limit_messages=2",
        "support.confirm=true",
        "decider@system_two=constant",
        "system_two.answer=disputes",
    )

    rows = pq.read_table(run_dir / "assignments.parquet").to_pylist()
    assert {(r["system_two_verdict"], r["confirmed"]) for r in rows} == {
        ("disputes", False)
    }
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    calls = summary["confirm"]["calls"]
    assert (calls["pairs"], calls["confirmed_share"]) == (4, 0.0)
    assert summary["confirm"]["supporting_confirmed"] == {"n1": 0, "n2": 0}
    assert "System 2 confirmed 0 of 4 pairs" in capsys.readouterr().out

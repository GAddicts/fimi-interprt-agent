"""Summary tables: narratives gain their evidence and summary columns."""

import json

import pyarrow.parquet as pq
import pytest

from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.steps.evidence.steps import Evidence
from fimi_interprt_agent.pipeline.steps.summary import report
from fimi_interprt_agent.pipeline.steps.summary.steps import SummaryResult


def test_narratives_keep_their_columns_and_gain_evidence_and_summary(
    tmp_path, write_table
):
    write_table(
        tmp_path, "n", {"id": ["a", "b"], "status": ["selected", "unsupported"]}
    )
    evidence = Evidence("a", "ok", (), 2, 3, 3, 6, None, 6, 6, 0, 0, 0)
    result = SummaryResult("a", "Text.", "check_failed", ("words", "numbers"), 3, 1, 1)

    report.write_narratives(
        [evidence], [result], source=tmp_path / "n.parquet", dest=tmp_path / "n.parquet"
    )

    rows = pq.read_table(tmp_path / "n.parquet").to_pylist()
    assert list(rows[0]) == [
        "id",
        "status",
        "evidence_status",
        "quotes",
        "single_text_sources",
        "summary",
        "summary_status",
        "summary_checks_failed",
        "summary_calls",
    ]
    assert [(r["evidence_status"], r["summary_checks_failed"]) for r in rows] == [
        ("ok", "words,numbers"),
        (None, None),
    ]


def test_writing_narratives_twice_replaces_the_added_columns(tmp_path, write_table):
    write_table(tmp_path, "n", {"id": ["a"]})
    path = tmp_path / "n.parquet"
    evidence = Evidence("a", "thin", (), 0, 0, 0, 0, None, 0, 0, 0, 0, 0)

    report.write_narratives([evidence], [], source=path, dest=path)
    report.write_narratives([], [], source=path, dest=path)

    assert pq.read_table(path).column("evidence_status").to_pylist() == [None]


def test_copied_trace_drops_earlier_summary_records(tmp_path):
    source = tmp_path / "old.jsonl"
    source.write_text(
        json.dumps({"scope": "s"}) + "\n" + json.dumps({"step": "summary"}) + "\n",
        encoding="utf-8",
    )

    report.copy_trace(source, tmp_path / "new.jsonl")

    assert (tmp_path / "new.jsonl").read_text("utf-8") == '{"scope": "s"}\n'


def test_a_missing_prompt_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="restore it from git"):
        report.read_prompt(tmp_path)

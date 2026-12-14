"""Evidence tables: supporters come from stating rows, quotes keep their columns."""

from datetime import UTC, datetime

import pyarrow.parquet as pq
import pytest

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.steps.evidence import report
from fimi_interprt_agent.pipeline.steps.evidence.steps import Evidence, Quote
from fimi_interprt_agent.pipeline.steps.support.steps import MessageInfo


def _assignments(write_table, folder, end=4):
    write_table(
        folder,
        "assignments",
        {
            "narrative_id": ["n", "n", "n"],
            "message_id": ["a", "a2", "b"],
            "representative_id": ["a", "a", "b"],
            "verdict": ["states", "states", "unrelated"],
            "states": [0.9, 0.9, 0.1],
            "passage_start": [0, 0, 0],
            "passage_end": [end, end, 4],
        },
    )


def test_supporters_are_stating_families_with_all_their_members(tmp_path, write_table):
    _assignments(write_table, tmp_path)

    found = report.read_supporters(tmp_path, {"a": "text", "b": "text"})

    assert [(s.representative_id, s.members) for s in found["n"]] == [
        ("a", ("a", "a2"))
    ]


def test_a_passage_outside_its_text_names_the_manifest(tmp_path, write_table):
    _assignments(write_table, tmp_path, end=99)

    with pytest.raises(DataError, match="point manifest"):
        report.read_supporters(tmp_path, {"a": "text", "b": "text"})


def test_a_folder_without_narratives_names_narratives_dir(tmp_path):
    with pytest.raises(DataError, match="narratives_dir"):
        report.read_narratives(tmp_path)


def test_evidence_rows_hold_the_quote_its_offsets_source_and_time(tmp_path):
    time = datetime(2026, 10, 3, tzinfo=UTC)
    quotes = (
        Quote("n", "a", 0, 4, "text", 0.9, 1),
        Quote("n", "b", 2, 6, "more", 0.8, 2),
    )
    evidence = Evidence("n", "thin", quotes, 1, 2, 2, 4, None, 4, 4, 0, 0, 0)

    report.write_evidence(
        [evidence], {"a": MessageInfo("c", "s", time)}, tmp_path / "e.parquet"
    )

    rows = pq.read_table(tmp_path / "e.parquet").to_pylist()
    assert list(rows[0]) == [
        "narrative_id",
        "message_id",
        "rank",
        "reported",
        "quote",
        "start",
        "end",
        "probability",
        "source",
        "time",
    ]
    assert [(r["reported"], r["source"], r["time"]) for r in rows] == [
        (True, "s", time),
        (False, None, None),
    ]


def test_supporters_of_a_confirmed_narrative_are_only_its_confirmed_families(
    tmp_path, write_table
):
    write_table(
        tmp_path,
        "assignments",
        {
            "narrative_id": ["n", "n", "m"],
            "message_id": ["a", "b", "a"],
            "representative_id": ["a", "b", "a"],
            "verdict": ["states", "states", "states"],
            "states": [0.9, 0.9, 0.9],
            "passage_start": [0, 0, 0],
            "passage_end": [4, 4, 4],
            "confirmed": [False, True, None],
            "confirm_status": ["answered", "answered", None],
        },
    )

    found = report.read_supporters(tmp_path, {"a": "text", "b": "text"})

    assert [s.representative_id for s in found["n"]] == ["b"]
    assert [s.representative_id for s in found["m"]] == ["a"]

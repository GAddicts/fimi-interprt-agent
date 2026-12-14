"""Support tables: assignments per member message, and the narratives table read."""

import pyarrow.parquet as pq
import pytest

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.steps.sampling.passages import Passage
from fimi_interprt_agent.pipeline.steps.support import report
from fimi_interprt_agent.pipeline.steps.support.steps import Assignment, Confirmation


def test_every_member_of_a_family_gets_its_representatives_verdict(tmp_path):
    found = Assignment("n", "r", "answered", "states", 0.9, 0.0, Passage(0, 4), 1, 2, 1)
    path = tmp_path / "assignments.parquet"

    report.write_assignments([found], {"r": ("r", "m")}, path)

    rows = pq.read_table(path).to_pylist()
    assert pq.read_schema(path).names == [
        "narrative_id",
        "message_id",
        "representative_id",
        "verdict",
        "status",
        "states",
        "disputes",
        "passage_start",
        "passage_end",
        "in_cluster",
    ]
    assert [(r["message_id"], r["verdict"], r["passage_end"]) for r in rows] == [
        ("r", "states", 4),
        ("m", "states", 4),
    ]


def test_narratives_table_with_a_repeated_id_is_refused(tmp_path, write_table):
    write_table(tmp_path, "n", {"id": ["a", "a"], "sentence": ["x", "y"]})

    with pytest.raises(DataError, match="an id repeats"):
        report.read_narratives(
            tmp_path / "n.parquet", id_column="id", sentence_column="sentence"
        )


def test_messages_table_is_read_up_to_its_limit(tmp_path, write_table):
    write_table(tmp_path, "m", {"id": [1, 2, 3], "text": ["a", None, "c"]})

    texts = report.read_messages(
        tmp_path / "m.parquet", id_column="id", text_column="text", limit=2
    )

    assert texts == {"1": "a", "2": ""}


def test_a_missing_table_is_refused_naming_its_setting(tmp_path):
    with pytest.raises(DataError, match="point messages at a parquet file"):
        report.read_messages(
            tmp_path / "none.parquet", id_column="id", text_column="text", limit=None
        )


def test_pairs_read_once_each_in_table_order(tmp_path, write_table):
    write_table(tmp_path, "p", {"n": ["a", "b", "a"], "m": ["x", "y", "x"]})

    pairs = report.read_pairs(
        tmp_path / "p.parquet", narrative_column="n", message_column="m"
    )

    assert pairs == [("a", "x"), ("b", "y")]


def test_stated_pairs_keep_their_passage_and_families_list_every_member(
    tmp_path, write_table
):
    write_table(
        tmp_path,
        "assignments",
        {
            "narrative_id": ["n", "n", "n", "m"],
            "message_id": ["r", "r2", "q", "r"],
            "representative_id": ["r", "r", "q", "r"],
            "verdict": ["states", "states", "unrelated", "disputes"],
            "passage_start": [2, 2, 0, 0],
            "passage_end": [9, 9, 4, 4],
        },
    )

    stated = report.read_stated(tmp_path / "assignments.parquet")

    assert stated.passages == {("n", "r"): Passage(2, 9)}
    assert stated.members == {"r": ("r", "r2"), "q": ("q",)}


def test_confirmation_reaches_every_member_row_and_replaces_older_columns(tmp_path):
    found = Assignment("n", "r", "answered", "states", 0.9, 0.0, Passage(0, 4), 1, 2, 1)
    other = Assignment("m", "r", "answered", "states", 0.9, 0.0, Passage(0, 4), 1, 2, 1)
    path = tmp_path / "assignments.parquet"
    report.write_assignments([found, other], {"r": ("r", "r2")}, path)
    old = Confirmation("n", "r", "failed", None, 0, 0)
    new = Confirmation("n", "r", "answered", "unrelated", 3, 1)

    report.add_confirmation(path, [old])
    report.add_confirmation(path, [new])

    rows = pq.read_table(path).to_pylist()
    assert [(r["narrative_id"], r["confirmed"], r["confirm_status"]) for r in rows] == [
        ("n", False, "answered"),
        ("n", False, "answered"),
        ("m", None, None),
        ("m", None, None),
    ]

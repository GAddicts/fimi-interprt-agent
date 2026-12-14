"""Loading reads a folder of five parquet tables into one stored run."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from nuikit.errors import DataError

from fimi_interprt_agent.evaluation.stored_runs import loading


def _write_run(
    folder: Path,
    write_table: Callable[..., None],
    *,
    run_ids: tuple[str, str] = ("r1", "r1"),
) -> None:
    write_table(
        folder,
        "etl",
        {
            "id": ["m1", "m2", "m3"],
            "text": ["t1", "t2", None],
            "translated_text": ["x1", "x2", "x3"],
            "source": ["tg", "tg", "web"],
            "url": ["u1", "u2", "u3"],
            "datetime": [datetime(2024, 1, 1, tzinfo=UTC), None, None],
        },
    )
    write_table(
        folder,
        "etl2cluster",
        {
            "etl_id": ["m3", "m1", "m2"],
            "cluster_resume_id": ["c1", "c1", "c1"],
            "proba": [0.5, 0.9, 0.5],
            "is_selected": [True, True, False],
        },
    )
    write_table(
        folder,
        "cluster_resume",
        {
            "id": ["c1", "c2"],
            "run_id": list(run_ids),
            "cluster_id": [2, 1],
            "topic_code": ["T1", "T1"],
            "subtopic_code": ["T1.1", "T1.2"],
            "narrative": ["n1", None],
            "summary": ["s1", "s2"],
        },
    )
    write_table(
        folder,
        "cluster_review",
        {
            "cluster_resume_id": ["c1"],
            "topic_code": ["T2"],
            "subtopic_code": ["T2.1"],
            "narrative": ["reviewed"],
        },
    )
    write_table(
        folder,
        "topics_subtopics",
        {
            "topic_code": ["T1"],
            "topic_name": ["Topic"],
            "subtopic_code": ["T1.1"],
            "subtopic_name": ["Subtopic"],
        },
    )


def test_run_loads_with_its_members_and_selected_members(tmp_path, write_table):
    _write_run(tmp_path, write_table)

    run = loading.load(tmp_path)

    assert run.run_id == "r1"
    assert [cluster.number for cluster in run.clusters] == [1, 2]
    cluster = run.clusters[1]
    assert cluster.member_ids == ("m1", "m2", "m3")
    assert cluster.selected_ids == ("m1", "m3")
    assert run.messages["m3"].text == ""
    assert run.messages["m1"].time == datetime(2024, 1, 1, tzinfo=UTC)
    assert run.messages["m2"].time is None
    assert run.clusters[0].narrative == ""
    assert run.taxonomy[0].subtopic_name == "Subtopic"


def test_review_is_attached_to_its_cluster_by_id(tmp_path, write_table):
    _write_run(tmp_path, write_table)

    run = loading.load(tmp_path)

    assert run.reviews["c1"].narrative == "reviewed"
    assert "c2" not in run.reviews


def test_missing_table_raises_data_error_naming_the_file(tmp_path, write_table):
    _write_run(tmp_path, write_table)
    (tmp_path / "cluster_review.parquet").unlink()

    with pytest.raises(DataError, match=r"cluster_review\.parquet is missing"):
        loading.load(tmp_path)


def test_missing_column_raises_data_error_naming_the_column(tmp_path, write_table):
    _write_run(tmp_path, write_table)
    write_table(tmp_path, "topics_subtopics", {"topic_code": ["T1"]})

    with pytest.raises(DataError, match="column topic_name is missing"):
        loading.load(tmp_path)


def test_member_row_without_message_is_dropped_and_counted(tmp_path, write_table):
    _write_run(tmp_path, write_table)
    write_table(
        tmp_path,
        "etl2cluster",
        {
            "etl_id": ["m1", "ghost"],
            "cluster_resume_id": ["c1", "c1"],
            "proba": [0.9, 0.8],
            "is_selected": [True, True],
        },
    )

    run = loading.load(tmp_path)

    assert run.clusters[1].member_ids == ("m1",)
    assert run.clusters[1].selected_ids == ("m1",)
    assert run.dropped_member_count == 1


def test_two_run_ids_in_cluster_resume_raise_data_error(tmp_path, write_table):
    _write_run(tmp_path, write_table, run_ids=("r1", "r2"))

    with pytest.raises(DataError, match="holds one run"):
        loading.load(tmp_path)

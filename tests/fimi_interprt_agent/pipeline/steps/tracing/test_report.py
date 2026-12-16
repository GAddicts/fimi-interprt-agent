"""A run is read by status, its support only as far as System 2 confirmed it."""

import pytest

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.steps.tracing import report


def test_only_narratives_of_the_statuses_asked_are_read(tmp_path, write_table):
    write_table(
        tmp_path,
        "narratives",
        {
            "id": ["n1", "n2"],
            "sentence": ["A.", "B."],
            "status": ["selected", "review"],
        },
    )

    found = report.read_narratives(tmp_path, statuses=["selected"])

    assert [(c.id, c.sentence) for c in found] == [("n1", "A.")]


def test_a_narrative_system_two_read_keeps_only_its_confirmed_messages(
    tmp_path, write_table
):
    write_table(
        tmp_path,
        "assignments",
        {
            "narrative_id": ["n1", "n1", "n2", "n2", "n2"],
            "message_id": ["a1", "a2", "a3", "a4", "a3"],
            "verdict": ["states", "states", "states", "unrelated", "states"],
            "confirm_status": ["answered", "answered", None, None, None],
            "confirmed": [True, False, None, None, None],
        },
    )

    found = report.read_supporting(tmp_path, ["n1", "n2", "n3"])

    assert found == {"n1": ["a1"], "n2": ["a3"], "n3": []}


def test_a_folder_without_the_tables_is_a_data_error(tmp_path):
    with pytest.raises(DataError, match="point run_dir"):
        report.read_supporting(tmp_path, ["n1"])

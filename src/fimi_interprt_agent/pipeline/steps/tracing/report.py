"""Read an interpreter run's narratives and support; write the post traces."""

import json
from collections.abc import Collection, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from attrs import asdict

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.steps.support.steps import Candidate
from fimi_interprt_agent.pipeline.steps.tracing.steps import PostTrace, TraceSummary

_NARRATIVES_FILE = "narratives.parquet"
_ASSIGNMENTS_FILE = "assignments.parquet"
TRACES_FILE = "post_traces.parquet"
_SUMMARY_FILE = "summary.json"
_ASSIGNMENT_COLUMNS = ["narrative_id", "message_id", "verdict"]
# Written when System 2 confirmed the support; absent from older runs.
_CONFIRM_COLUMNS = ["confirm_status", "confirmed"]
_TRACES_SCHEMA = pa.schema(
    [
        ("narrative_id", pa.string()),
        ("message_id", pa.string()),
        ("route", pa.string()),
        ("similarity", pa.float64()),
        ("platform", pa.string()),
        ("posted_at", pa.timestamp("us", tz="UTC")),
        ("verdict", pa.string()),
        ("states", pa.float64()),
        ("article_id", pa.string()),
    ]
)


def read_narratives(folder: Path, *, statuses: Collection[str]) -> list[Candidate]:
    """Return the narratives of a run folder whose status is in `statuses`.

    Raises:
        DataError: The table is missing or lacks a column.
    """
    path = _required(folder, _NARRATIVES_FILE)
    loading.require_columns(path, ["id", "sentence", "status"])
    rows = pq.read_table(path, columns=["id", "sentence", "status"]).to_pylist()
    return [
        Candidate(id=str(r["id"]), sentence=str(r["sentence"]), scope="all")
        for r in rows
        if r["status"] in statuses
    ]


def read_supporting(
    folder: Path, narrative_ids: Collection[str]
) -> dict[str, list[str]]:
    """Return, per narrative of `narrative_ids`, the messages that state it.

    A narrative whose support System 2 was asked about keeps only the messages
    it confirmed. Every narrative of `narrative_ids` gets a list, maybe empty.

    Raises:
        DataError: The table is missing or lacks a column.
    """
    path = _required(folder, _ASSIGNMENTS_FILE)
    loading.require_columns(path, _ASSIGNMENT_COLUMNS)
    confirming = _CONFIRM_COLUMNS[0] in pq.read_schema(path).names
    columns = _ASSIGNMENT_COLUMNS + (_CONFIRM_COLUMNS if confirming else [])
    rows = pq.read_table(path, columns=columns).to_pylist()
    asked = {
        str(r["narrative_id"])
        for r in rows
        if confirming and r["confirm_status"] is not None
    }
    found: dict[str, list[str]] = {n: [] for n in narrative_ids}
    for row in rows:
        narrative = str(row["narrative_id"])
        if (
            narrative in found
            and row["verdict"] == "states"
            and (narrative not in asked or row["confirmed"])
        ):
            found[narrative].append(str(row["message_id"]))
    return {n: list(dict.fromkeys(ids)) for n, ids in found.items()}


def _required(folder: Path, name: str) -> Path:
    path = folder / name
    if not path.is_file():
        raise DataError(
            f"no {name} in {folder}; point run_dir at an interpret or name-clusters "
            "run folder"
        )
    return path


def write_traces(traces: Sequence[PostTrace], path: Path) -> None:
    """Write one row per trace, in order."""
    rows = [asdict(t) for t in traces]
    pq.write_table(pa.Table.from_pylist(rows, schema=_TRACES_SCHEMA), path)


def write_summary(summary: TraceSummary, run_dir: Path) -> None:
    """Write the figures of a trace run as summary.json in `run_dir`."""
    text = json.dumps(asdict(summary), ensure_ascii=False, indent=2)
    (run_dir / _SUMMARY_FILE).write_text(text + "\n", encoding="utf-8")

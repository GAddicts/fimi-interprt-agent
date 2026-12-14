"""Read a naming run's narratives and support; write the quotes as evidence.parquet."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.steps.evidence.steps import (
    Evidence,
    Narrative,
    Supporter,
)
from fimi_interprt_agent.pipeline.steps.support.steps import MessageInfo

NARRATIVES_FILE = "narratives.parquet"
_ASSIGNMENTS_FILE = "assignments.parquet"
EVIDENCE_FILE = "evidence.parquet"
_ASSIGNMENT_COLUMNS = [
    "narrative_id",
    "message_id",
    "representative_id",
    "verdict",
    "states",
    "passage_start",
    "passage_end",
]
# Written when System 2 confirmed the support; absent from older runs.
_CONFIRM_COLUMNS = ["confirm_status", "confirmed"]
_EVIDENCE_SCHEMA = pa.schema(
    [
        ("narrative_id", pa.string()),
        ("message_id", pa.string()),
        ("rank", pa.int64()),
        ("reported", pa.bool_()),
        ("quote", pa.string()),
        ("start", pa.int64()),
        ("end", pa.int64()),
        ("probability", pa.float64()),
        ("source", pa.string()),
        ("time", pa.timestamp("us", tz="UTC")),
    ]
)


def read_narratives(folder: Path) -> list[Narrative]:
    """Return the narratives of a naming run folder, in table order.

    Raises:
        DataError: The table is missing or lacks a column.
    """
    path = _required(folder, NARRATIVES_FILE)
    loading.require_columns(path, ["id", "sentence", "status"])
    rows = pq.read_table(path, columns=["id", "sentence", "status"]).to_pylist()
    return [Narrative(str(r["id"]), str(r["sentence"]), str(r["status"])) for r in rows]


def read_supporters(
    folder: Path, texts: Mapping[str, str]
) -> dict[str, list[Supporter]]:
    """Return, per narrative id, the families of a naming run that state it.

    For a narrative whose support System 2 was asked about, only the families
    it confirmed count.

    Raises:
        DataError: The table is missing or lacks a column, or a passage lies
            outside its text: the run read another manifest.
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
    families: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row["verdict"] == "states" and (
            str(row["narrative_id"]) not in asked or row["confirmed"]
        ):
            key = (str(row["narrative_id"]), str(row["representative_id"]))
            families.setdefault(key, []).append(row)
    found: dict[str, list[Supporter]] = {}
    for (narrative_id, rep), rows in families.items():
        first = rows[0]
        start, end = int(first["passage_start"]), int(first["passage_end"])
        if rep not in texts or end > len(texts[rep]):
            raise DataError(
                f"{path}: the passage of {rep} lies outside its text; point manifest "
                "at the manifest the naming run read"
            )
        found.setdefault(narrative_id, []).append(
            Supporter(
                narrative_id=narrative_id,
                representative_id=rep,
                members=tuple(str(r["message_id"]) for r in rows),
                states=float(first["states"]),
                passage_start=start,
                passage_end=end,
            )
        )
    return found


def _required(folder: Path, name: str) -> Path:
    path = folder / name
    if not path.is_file():
        raise DataError(
            f"no {name} in {folder}; point narratives_dir at a name-clusters or "
            "interpret run folder"
        )
    return path


def write_evidence(
    evidence: Sequence[Evidence], info: Mapping[str, MessageInfo], path: Path
) -> None:
    """Write one row per sentence kept, its rank and whether it is a reported quote."""
    rows = []
    for e in evidence:
        for q in e.quotes:
            known = info.get(q.message_id)
            rows.append(
                {
                    "narrative_id": q.narrative_id,
                    "message_id": q.message_id,
                    "rank": q.rank,
                    "reported": q.rank <= e.reported,
                    "quote": q.text,
                    "start": q.start,
                    "end": q.end,
                    "probability": q.states,
                    "source": None if known is None else known.source,
                    "time": None if known is None else known.time,
                }
            )
    pq.write_table(pa.Table.from_pylist(rows, schema=_EVIDENCE_SCHEMA), path)

"""Read narratives and messages tables; write assignments and a match's summary."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from attrs import asdict

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Assignment,
    Candidate,
    MatchSummary,
)

ASSIGNMENTS_FILE = "assignments.parquet"
_SUMMARY_FILE = "summary.json"
_ASSIGNMENTS_SCHEMA = pa.schema(
    [
        ("narrative_id", pa.string()),
        ("message_id", pa.string()),
        ("representative_id", pa.string()),
        ("verdict", pa.string()),
        ("status", pa.string()),
        ("states", pa.float64()),
        ("disputes", pa.float64()),
        ("passage_start", pa.int64()),
        ("passage_end", pa.int64()),
        ("in_cluster", pa.bool_()),
    ]
)


def read_narratives(
    path: Path, *, id_column: str, sentence_column: str
) -> list[Candidate]:
    """Return the narratives of a parquet table as candidates of one scope, `all`.

    Raises:
        DataError: The table is missing or lacks a column, an id repeats, or a
            sentence is empty.
    """
    _require_file(path, "narratives")
    loading.require_columns(path, [id_column, sentence_column])
    table = pq.read_table(path, columns=[id_column, sentence_column])
    ids = [str(i) for i in table.column(id_column).to_pylist()]
    sentences = table.column(sentence_column).to_pylist()
    if len(set(ids)) < len(ids):
        raise DataError(
            f"{path}: an id repeats in {id_column}; give each narrative its own"
        )
    if not all(isinstance(s, str) and s.strip() for s in sentences):
        raise DataError(
            f"{path}: a sentence in {sentence_column} is empty; fill or drop it"
        )
    return [
        Candidate(id=i, sentence=s.strip(), scope="all")
        for i, s in zip(ids, sentences, strict=True)
    ]


def read_messages(
    path: Path, *, id_column: str, text_column: str, limit: int | None
) -> dict[str, str]:
    """Return the first `limit` messages of a parquet table by id; None: all.

    A null text becomes empty.

    Raises:
        DataError: The table is missing or lacks a column.
    """
    _require_file(path, "messages")
    loading.require_columns(path, [id_column, text_column])
    table = pq.read_table(path, columns=[id_column, text_column])
    if limit is not None:
        table = table.slice(0, limit)
    return {
        str(i): "" if t is None else str(t)
        for i, t in zip(
            table.column(id_column).to_pylist(),
            table.column(text_column).to_pylist(),
            strict=True,
        )
    }


def read_pairs(
    path: Path, *, narrative_column: str, message_column: str
) -> list[tuple[str, str]]:
    """Return the distinct (narrative id, message id) pairs of a parquet table.

    Raises:
        DataError: The table is missing or lacks a column.
    """
    _require_file(path, "pairs")
    loading.require_columns(path, [narrative_column, message_column])
    table = pq.read_table(path, columns=[narrative_column, message_column])
    pairs = zip(
        table.column(narrative_column).to_pylist(),
        table.column(message_column).to_pylist(),
        strict=True,
    )
    return list(dict.fromkeys((str(n), str(m)) for n, m in pairs))


def _require_file(path: Path, key: str) -> None:
    if not path.is_file():
        raise DataError(f"no table {path}; point {key} at a parquet file")


def write_assignments(
    assignments: Sequence[Assignment],
    members: Mapping[str, Sequence[str]],
    path: Path,
    *,
    in_cluster: Mapping[str, bool] | None = None,
) -> None:
    """Write one row per narrative and member message, with its family's verdict.

    `members` maps each representative to its family's members; the passage
    offsets are those of the representative's text. `in_cluster` tells of each
    representative whether its family is in a cluster; None leaves the column
    null.
    """
    rows = [
        {
            "narrative_id": a.narrative_id,
            "message_id": member,
            "representative_id": a.representative_id,
            "verdict": a.verdict,
            "status": a.status,
            "states": a.states,
            "disputes": a.disputes,
            "passage_start": a.passage.start if a.passage else None,
            "passage_end": a.passage.end if a.passage else None,
            "in_cluster": (
                None if in_cluster is None else in_cluster[a.representative_id]
            ),
        }
        for a in assignments
        for member in members[a.representative_id]
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=_ASSIGNMENTS_SCHEMA), path)


def write_summary(summary: MatchSummary, run_dir: Path) -> None:
    """Write a match's summary as summary.json in `run_dir`."""
    text = json.dumps(asdict(summary), ensure_ascii=False, indent=2)
    (run_dir / _SUMMARY_FILE).write_text(text + "\n", encoding="utf-8")

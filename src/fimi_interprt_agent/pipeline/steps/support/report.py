"""Read narratives, messages and assignments tables; write assignments and summaries."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from attrs import asdict, frozen

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.steps.sampling.passages import Passage
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Assignment,
    Candidate,
    Confirmation,
    MatchConfirm,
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

_CONFIRM_COLUMNS = pa.schema(
    [
        ("system_two_verdict", pa.string()),
        ("confirmed", pa.bool_()),
        ("confirm_status", pa.string()),
    ]
)
_STORED_COLUMNS = [
    "narrative_id",
    "message_id",
    "representative_id",
    "verdict",
    "passage_start",
    "passage_end",
]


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


def write_summary(
    summary: MatchSummary,
    run_dir: Path,
    *,
    confirm: MatchConfirm | None = None,
) -> None:
    """Write a match's summary as summary.json in `run_dir`.

    `confirm` holds the figures of System 2's confirmation, under `confirm`;
    None: it did not run.
    """
    figures = asdict(summary)
    if confirm is not None:
        figures["confirm"] = asdict(confirm)
    text = json.dumps(figures, ensure_ascii=False, indent=2)
    (run_dir / _SUMMARY_FILE).write_text(text + "\n", encoding="utf-8")


@frozen
class Stated:
    """The (narrative, representative) pairs of an assignments table that state.

    `passages` maps each pair to the passage its verdict stands on, in table
    order; `members` maps each representative to its family's messages.
    """

    passages: Mapping[tuple[str, str], Passage]
    members: Mapping[str, tuple[str, ...]]


def read_stated(path: Path) -> Stated:
    """Return the pairs of an assignments table whose verdict is `states`.

    Raises:
        DataError: The table is missing or lacks a column.
    """
    _require_file(path, "narratives_dir")
    loading.require_columns(path, _STORED_COLUMNS)
    passages: dict[tuple[str, str], Passage] = {}
    members: dict[str, list[str]] = {}
    for row in pq.read_table(path, columns=_STORED_COLUMNS).to_pylist():
        rep, message = str(row["representative_id"]), str(row["message_id"])
        family = members.setdefault(rep, [])
        if message not in family:
            family.append(message)
        if row["verdict"] == "states":
            key = (str(row["narrative_id"]), rep)
            passages.setdefault(
                key, Passage(int(row["passage_start"]), int(row["passage_end"]))
            )
    return Stated(passages, {rep: tuple(ms) for rep, ms in members.items()})


def add_confirmation(path: Path, confirmations: Sequence[Confirmation]) -> None:
    """Add System 2's verdict, whether it confirms, and its call's status.

    Every member row of a pair asked about gets its family's; other rows get
    nulls. Columns of the same names are replaced.
    """
    table = pq.read_table(path)
    table = table.drop_columns(
        [n for n in _CONFIRM_COLUMNS.names if n in table.column_names]
    )
    by_pair = {(c.narrative_id, c.representative_id): c for c in confirmations}
    found = [
        by_pair.get((str(n), str(r)))
        for n, r in zip(
            table.column("narrative_id").to_pylist(),
            table.column("representative_id").to_pylist(),
            strict=True,
        )
    ]
    values = {
        "system_two_verdict": [None if c is None else c.verdict for c in found],
        "confirmed": [None if c is None else c.confirmed for c in found],
        "confirm_status": [None if c is None else c.status for c in found],
    }
    for field in _CONFIRM_COLUMNS:
        table = table.append_column(field, pa.array(values[field.name], field.type))
    pq.write_table(table, path)

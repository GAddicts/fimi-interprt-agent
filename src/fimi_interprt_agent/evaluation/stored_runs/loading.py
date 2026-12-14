"""Load a stored run's parquet tables into records."""

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import structlog

from nuikit.errors import DataError

from fimi_interprt_agent.evaluation.stored_runs.model import (
    Cluster,
    Message,
    Review,
    StoredRun,
    Subtopic,
)
from fimi_interprt_agent.pipeline.inputs.manifests import loading as manifest_loading

log = structlog.stdlib.get_logger()

type Row = dict[str, Any]

_MESSAGE_COLUMNS = ["id", "text", "translated_text", "source", "url", "datetime"]
_MEMBER_COLUMNS = ["etl_id", "cluster_resume_id", "proba", "is_selected"]
_CLUSTER_COLUMNS = [
    "id",
    "run_id",
    "cluster_id",
    "topic_code",
    "subtopic_code",
    "narrative",
    "summary",
]
_REVIEW_COLUMNS = ["cluster_resume_id", "topic_code", "subtopic_code", "narrative"]
_TAXONOMY_COLUMNS = ["topic_code", "topic_name", "subtopic_code", "subtopic_name"]


def load(db_dir: Path) -> StoredRun:
    """Load the stored run in `db_dir`; members without a message are dropped."""
    message_rows = _read(db_dir, "etl", _MESSAGE_COLUMNS)
    member_rows = _read(db_dir, "etl2cluster", _MEMBER_COLUMNS)
    cluster_rows = _read(db_dir, "cluster_resume", _CLUSTER_COLUMNS)
    review_rows = _read(db_dir, "cluster_review", _REVIEW_COLUMNS)
    taxonomy_rows = _read(db_dir, "topics_subtopics", _TAXONOMY_COLUMNS)

    run_ids = {row["run_id"] for row in cluster_rows}
    if len(run_ids) != 1:
        raise DataError(
            f"cluster_resume.parquet in {db_dir} holds {len(run_ids)} run ids; "
            "a folder holds one run, so split the folder per run"
        )

    messages = {
        row["id"]: Message(
            id=row["id"],
            text=_text(row["text"]),
            translated_text=_text(row["translated_text"]),
            source=_text(row["source"]),
            url=_text(row["url"]),
            time=row["datetime"],
        )
        for row in message_rows
    }

    members: dict[str, list[Row]] = {}
    dropped = 0
    for row in member_rows:
        if row["etl_id"] in messages:
            members.setdefault(row["cluster_resume_id"], []).append(row)
        else:
            dropped += 1
    if dropped:
        log.warning("members_without_message_dropped", count=dropped)

    clusters = tuple(
        sorted(
            (_cluster(row, members.get(row["id"], [])) for row in cluster_rows),
            key=lambda cluster: cluster.number,
        )
    )
    reviews = {
        row["cluster_resume_id"]: Review(
            topic_code=_text(row["topic_code"]),
            subtopic_code=_text(row["subtopic_code"]),
            narrative=_text(row["narrative"]),
        )
        for row in review_rows
    }
    taxonomy = tuple(
        Subtopic(**{name: _text(row[name]) for name in _TAXONOMY_COLUMNS})
        for row in taxonomy_rows
    )
    return StoredRun(
        run_id=run_ids.pop(),
        messages=messages,
        clusters=clusters,
        reviews=reviews,
        taxonomy=taxonomy,
        dropped_member_count=dropped,
    )


def _read(db_dir: Path, table: str, columns: list[str]) -> list[Row]:
    """Return the `columns` of `<table>.parquet` in `db_dir` as one dict per row."""
    path = db_dir / f"{table}.parquet"
    if not path.is_file():
        raise DataError(
            f"{path.name} is missing from {db_dir}; "
            "point stored_run_dir at a folder with the five stored-run tables"
        )
    manifest_loading.require_columns(path, columns)
    return pq.read_table(path, columns=columns).to_pylist()


def _text(value: str | None) -> str:
    return "" if value is None else value


def _cluster(row: Row, member_rows: list[Row]) -> Cluster:
    ordered = sorted(
        member_rows,
        key=lambda member: (-(member["proba"] or 0.0), member["etl_id"]),
    )
    return Cluster(
        id=row["id"],
        number=row["cluster_id"],
        narrative=_text(row["narrative"]),
        summary=_text(row["summary"]),
        topic_code=_text(row["topic_code"]),
        subtopic_code=_text(row["subtopic_code"]),
        member_ids=tuple(member["etl_id"] for member in ordered),
        selected_ids=tuple(
            member["etl_id"] for member in ordered if member["is_selected"]
        ),
    )

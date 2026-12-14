"""Convert the BigQuery dump in `data/bigquery/` to `data/stored_runs/<run_id>/`.

Every value in the dump is a JSON string, because `bq` writes it so. This script
types the values and writes the five parquet tables that
`fimi_interprt_agent.evaluation.stored_runs.loading.load` reads, for each run in
`chosen_runs.txt`. A run folder that already holds all five tables is skipped
unless `--force` is given.

Run it with
`env -u VIRTUAL_ENV uv run python scripts/convert_bigquery_runs.py [--force]`.
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from fimi_interprt_agent.paths import DATA_DIR

SOURCE_DIR = DATA_DIR / "bigquery"
OUTPUT_DIR = DATA_DIR / "stored_runs"
TABLES = (
    "etl",
    "etl2cluster",
    "cluster_resume",
    "cluster_review",
    "topics_subtopics",
)
BATCH_ROWS = 5000

ETL_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("id", pa.string()),
        ("datetime", pa.timestamp("ns", tz="UTC")),
        ("url", pa.string()),
        ("source", pa.string()),
        ("text", pa.string()),
        ("translated_text", pa.string()),
    ]
)
ETL2CLUSTER_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("etl_id", pa.string()),
        ("cluster_resume_id", pa.string()),
        ("proba", pa.float64()),
        ("is_selected", pa.bool_()),
    ]
)
CLUSTER_RESUME_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("run_id", pa.string()),
        ("cluster_id", pa.int64()),
        ("topic_code", pa.string()),
        ("subtopic_code", pa.string()),
        ("narrative", pa.string()),
        ("summary", pa.string()),
    ]
)
CLUSTER_REVIEW_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("cluster_resume_id", pa.string()),
        ("topic_code", pa.string()),
        ("subtopic_code", pa.string()),
        ("narrative", pa.string()),
    ]
)
TOPICS_SUBTOPICS_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("topic_code", pa.string()),
        ("topic_name", pa.string()),
        ("subtopic_code", pa.string()),
        ("subtopic_name", pa.string()),
    ]
)

type Row = dict[str, Any]


def main() -> None:
    """Convert the chosen runs that are not converted yet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="Rewrite runs that are already converted."
    )
    force = parser.parse_args().force

    run_ids = (SOURCE_DIR / "chosen_runs.txt").read_text().split()
    todo = [run_id for run_id in run_ids if force or not _is_complete(run_id)]
    for run_id in run_ids:
        if run_id not in todo:
            print(f"{run_id}: skipped, all tables exist")
    if not todo:
        return
    for run_id in todo:
        (OUTPUT_DIR / run_id).mkdir(parents=True, exist_ok=True)

    counts: dict[str, dict[str, int]] = {run_id: {} for run_id in todo}
    small_tables = {
        "etl2cluster": (_jsonl(SOURCE_DIR / "etl2cluster_chosen.jsonl"), _member_row),
        "cluster_resume": (_json_array("cluster_resume_chosen.json"), _cluster_row),
        "cluster_review": (_jsonl(SOURCE_DIR / "cluster_review.jsonl"), _review_row),
        "topics_subtopics": (
            _json_array("topics_subtopics_chosen.json"),
            _taxonomy_row,
        ),
    }
    schemas = {
        "etl2cluster": ETL2CLUSTER_SCHEMA,
        "cluster_resume": CLUSTER_RESUME_SCHEMA,
        "cluster_review": CLUSTER_REVIEW_SCHEMA,
        "topics_subtopics": TOPICS_SUBTOPICS_SCHEMA,
    }
    for table, (rows, convert) in small_tables.items():
        by_run: dict[str, list[Row]] = defaultdict(list)
        for row in rows:
            if row["run_id"] in counts:
                by_run[row["run_id"]].append(convert(row))
        for run_id in todo:
            _write_small(run_id, table, schemas[table], by_run[run_id])
            counts[run_id][table] = len(by_run[run_id])

    etl_counts = _write_etl(todo)
    for run_id in todo:
        counts[run_id]["etl"] = etl_counts[run_id]
        summary = " ".join(f"{table}={counts[run_id][table]}" for table in TABLES)
        print(f"{run_id}: converted {summary}")


def _is_complete(run_id: str) -> bool:
    return all((OUTPUT_DIR / run_id / f"{table}.parquet").is_file() for table in TABLES)


def _jsonl(path: Path) -> Iterator[Row]:
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


def _json_array(name: str) -> list[Row]:
    return json.loads((SOURCE_DIR / name).read_text(encoding="utf-8"))


def _member_row(row: Row) -> Row:
    return {
        "run_id": row["run_id"],
        "etl_id": row["etl_id"],
        "cluster_resume_id": row["cluster_resume_id"],
        "proba": None if row["proba"] is None else float(row["proba"]),
        "is_selected": _to_bool(row["is_selected"]),
    }


def _to_bool(value: str | None) -> bool | None:
    return None if value is None else value.lower() == "true"


def _cluster_row(row: Row) -> Row:
    columns = CLUSTER_RESUME_SCHEMA.names
    converted = {name: row[name] for name in columns}
    converted["cluster_id"] = int(row["cluster_id"])
    return converted


def _review_row(row: Row) -> Row:
    return {name: row[name] for name in CLUSTER_REVIEW_SCHEMA.names}


def _taxonomy_row(row: Row) -> Row:
    return {name: row[name] for name in TOPICS_SUBTOPICS_SCHEMA.names}


def _etl_row(row: Row) -> Row:
    converted = {name: row[name] for name in ETL_SCHEMA.names}
    stamp = row["datetime"]
    converted["datetime"] = int(stamp) if stamp else None
    return converted


def _write_small(run_id: str, table: str, schema: pa.Schema, rows: list[Row]) -> None:
    """Write `rows` as `<table>.parquet` through a `.part` file."""
    final = OUTPUT_DIR / run_id / f"{table}.parquet"
    part = final.with_name(f"{final.name}.part")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), part)
    part.replace(final)


def _etl_table(rows: list[Row]) -> pa.Table:
    """Build an etl batch; `datetime` goes in as int64 nanoseconds, then is cast."""
    raw_schema = ETL_SCHEMA.set(
        ETL_SCHEMA.get_field_index("datetime"), pa.field("datetime", pa.int64())
    )
    return pa.Table.from_pylist(rows, schema=raw_schema).cast(ETL_SCHEMA)


def _write_etl(run_ids: list[str]) -> dict[str, int]:
    """Stream `etl_chosen.jsonl` into `etl.parquet` per run; return rows per run."""
    parts = {run_id: OUTPUT_DIR / run_id / "etl.parquet.part" for run_id in run_ids}
    writers = {
        run_id: pq.ParquetWriter(part, ETL_SCHEMA) for run_id, part in parts.items()
    }
    buffers: dict[str, list[Row]] = {run_id: [] for run_id in run_ids}
    counts = dict.fromkeys(run_ids, 0)
    try:
        for row in _jsonl(SOURCE_DIR / "etl_chosen.jsonl"):
            run_id = row["run_id"]
            if run_id not in buffers:
                continue
            buffers[run_id].append(_etl_row(row))
            counts[run_id] += 1
            if len(buffers[run_id]) >= BATCH_ROWS:
                writers[run_id].write_table(_etl_table(buffers[run_id]))
                buffers[run_id] = []
        for run_id, buffer in buffers.items():
            if buffer:
                writers[run_id].write_table(_etl_table(buffer))
    finally:
        for writer in writers.values():
            writer.close()
    for run_id, part in parts.items():
        part.replace(OUTPUT_DIR / run_id / "etl.parquet")
    return counts


if __name__ == "__main__":
    main()

"""Read a placement run's message topics; write the tables of chunk naming."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from attrs import asdict

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.steps.naming.chunks import (
    ChunkCandidate,
    ChunkCluster,
    ChunkNarrative,
    ChunkRead,
    MergePair,
)
from fimi_interprt_agent.pipeline.steps.naming.report import (
    MESSAGE_TOPICS_FILE,
    NARRATIVES_FILE,
    NARRATIVES_SCHEMA,
    TRACE_FILE,
)
from fimi_interprt_agent.pipeline.steps.naming.steps import TraceRecord
from fimi_interprt_agent.pipeline.steps.support import report as support_report
from fimi_interprt_agent.pipeline.steps.support.steps import Assignment, Confirmation

_CLUSTERS_FILE = "chunk_clusters.parquet"
_CANDIDATES_FILE = "chunk_candidates.parquet"
_PAIRS_FILE = "chunk_merge_pairs.parquet"
_READS_FILE = "chunk_assignments.parquet"

_CLUSTERS_SCHEMA = pa.schema(
    [
        ("cluster_id", pa.string()),
        ("chunks", pa.int64()),
        ("parents", pa.int64()),
        ("on_topic_share", pa.float64()),
        ("topic", pa.string()),
        ("named", pa.bool_()),
    ]
)
_CANDIDATES_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("cluster_id", pa.string()),
        ("topic", pa.string()),
        ("list", pa.string()),
        ("sentence", pa.string()),
        ("narrative_id", pa.string()),
    ]
)
_PAIRS_SCHEMA = pa.schema(
    [
        ("a", pa.string()),
        ("b", pa.string()),
        ("round", pa.int64()),
        ("kind", pa.string()),
        ("similarity", pa.float64()),
        ("states_ab", pa.float64()),
        ("states_ba", pa.float64()),
        ("asked", pa.bool_()),
        ("same", pa.bool_()),
    ]
)
_READS_SCHEMA = pa.schema(
    [
        ("narrative_id", pa.string()),
        ("chunk_id", pa.string()),
        ("parent_id", pa.string()),
        ("rank", pa.int64()),
        ("sampled", pa.bool_()),
        ("system_one", pa.string()),
        ("states", pa.float64()),
        ("confirm_asked", pa.bool_()),
        ("confirmed", pa.bool_()),
    ]
)
_ESTIMATES = ("chunks_exact", "parents_exact", "chunks_tail", "parents_tail")
_COUNT_COLUMNS = [
    ("list", pa.string()),
    ("cluster_ids", pa.list_(pa.string())),
    ("topics", pa.list_(pa.string())),
    ("candidates", pa.int64()),
    ("merge_round", pa.int64()),
    ("read_depth", pa.int64()),
    ("yes_chunks", pa.int64()),
    ("yes_parents", pa.int64()),
    ("confirmed_chunks", pa.int64()),
    ("confirmed_parents", pa.int64()),
    *(
        (f"{name}{end}", pa.float64())
        for name in _ESTIMATES
        for end in ("", "_low", "_high")
    ),
    ("exact_estimated", pa.bool_()),
    ("tail_estimated", pa.bool_()),
    ("estimated", pa.bool_()),
    ("tail_chunks", pa.int64()),
    ("tail_answered", pa.int64()),
    ("tail_yes", pa.int64()),
    ("tail_confirm_answered", pa.int64()),
    ("tail_confirmed", pa.int64()),
    ("chunks_total", pa.float64()),
    ("parents_total", pa.float64()),
]
_NARRATIVES_SCHEMA = pa.schema([*NARRATIVES_SCHEMA, *_COUNT_COLUMNS])


def read_topics(folder: Path) -> dict[str, str | None]:
    """Return each message's own topic in a placement run, None when it is on none.

    Raises:
        DataError: The table is missing or lacks a column.
    """
    path = folder / MESSAGE_TOPICS_FILE
    if not path.is_file():
        raise DataError(
            f"no {MESSAGE_TOPICS_FILE} in {folder}; point placements_dir at a "
            "place-clusters or interpret run folder"
        )
    columns = ["message_id", "topic", "on_topic"]
    loading.require_columns(path, columns)
    return {
        str(r["message_id"]): str(r["topic"])
        if r["on_topic"] and r["topic"] is not None
        else None
        for r in pq.read_table(path, columns=columns).to_pylist()
    }


def write(
    clusters: Sequence[ChunkCluster],
    candidates: Sequence[ChunkCandidate],
    *,
    group_of: Mapping[str, str],
    pairs: Sequence[MergePair],
    reads: Sequence[ChunkRead],
    run_dir: Path,
) -> None:
    """Write the chunk clusters, candidates, merge pairs and chunks read.

    `group_of` maps each candidate to the narrative it was merged into.
    """
    pq.write_table(
        pa.Table.from_pylist([asdict(c) for c in clusters], schema=_CLUSTERS_SCHEMA),
        run_dir / _CLUSTERS_FILE,
    )
    pq.write_table(
        pa.Table.from_pylist(
            [{**asdict(c), "narrative_id": group_of.get(c.id)} for c in candidates],
            schema=_CANDIDATES_SCHEMA,
        ),
        run_dir / _CANDIDATES_FILE,
    )
    pq.write_table(
        pa.Table.from_pylist([asdict(p) for p in pairs], schema=_PAIRS_SCHEMA),
        run_dir / _PAIRS_FILE,
    )
    rows = [
        {**asdict(r), "system_one": r.verdict, "confirm_asked": r.asked} for r in reads
    ]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=_READS_SCHEMA), run_dir / _READS_FILE
    )


def write_narratives(
    narratives: Sequence[ChunkNarrative],
    supported: tuple[Sequence[Assignment], Sequence[Confirmation]],
    trace: Sequence[TraceRecord],
    *,
    in_cluster: Mapping[str, bool],
    run_dir: Path,
) -> None:
    """Write the narratives, their supporting parents as assignments, and the trace.

    `supported` holds one assignment per narrative and confirmed parent message,
    with the passage of its best chunk, and System 2's confirmation of it, so
    evidence reads them as a naming run's confirmed support. `in_cluster` tells
    of each parent whether its message is in a cluster.
    """
    pq.write_table(
        pa.Table.from_pylist(
            [_narrative_row(n) for n in narratives], schema=_NARRATIVES_SCHEMA
        ),
        run_dir / NARRATIVES_FILE,
    )
    assignments, confirmations = supported
    path = run_dir / support_report.ASSIGNMENTS_FILE
    support_report.write_assignments(
        assignments,
        {a.representative_id: (a.representative_id,) for a in assignments},
        path,
        in_cluster=in_cluster,
    )
    support_report.add_confirmation(path, confirmations)
    with (run_dir / TRACE_FILE).open("w", encoding="utf-8") as file:
        for record in trace:
            file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def _narrative_row(n: ChunkNarrative) -> dict[str, object]:
    t = n.totals
    estimates: dict[str, object] = {}
    for name in _ESTIMATES:
        found = getattr(t, name)
        estimates[name] = None if found is None else found.value
        estimates[f"{name}_low"] = None if found is None else found.low
        estimates[f"{name}_high"] = None if found is None else found.high
    return {
        "id": n.id,
        "cluster_id": n.cluster_id,
        "scope": n.scope,
        "round": 1,
        "sentence": n.sentence,
        "kind": n.kind.kind,
        "kind_probability": n.kind.probability,
        "status": n.judgement.status,
        "reason": n.judgement.reason,
        "covered_by": None,
        "families": t.confirmed_parents,
        "unclustered": n.unclustered,
        "messages": t.confirmed_parents,
        "disputing": n.disputing,
        "clusters": n.clusters,
        "sources": n.sources,
        "earliest": n.earliest,
        "share": None,
        "complete": True,
        "sampled": t.estimated,
        "list": n.list,
        "cluster_ids": list(n.cluster_ids),
        "topics": list(n.topics),
        "candidates": n.candidates,
        "merge_round": n.merge_round,
        "read_depth": n.read_depth,
        "yes_chunks": t.yes_chunks,
        "yes_parents": t.yes_parents,
        "confirmed_chunks": t.confirmed_chunks,
        "confirmed_parents": t.confirmed_parents,
        **estimates,
        "exact_estimated": t.chunks_exact.estimated,
        "tail_estimated": t.tail_estimated,
        "estimated": t.estimated,
        "tail_chunks": t.tail_chunks,
        "tail_answered": t.tail_answered,
        "tail_yes": t.tail_yes,
        "tail_confirm_answered": t.tail_confirm_answered,
        "tail_confirmed": t.tail_confirmed,
        "chunks_total": t.chunks_total,
        "parents_total": t.parents_total,
    }

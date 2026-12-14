"""Read the prompt, phrases and placements; write narratives, clusters and the trace."""

import json
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from attrs import AttrsInstance, asdict, frozen

from nuikit.errors import ConfigError, DataError

from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.inputs.manifests.schema import Manifest
from fimi_interprt_agent.pipeline.steps.naming import steps
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    ClusterFigures,
    ConfirmedCover,
    Placements,
    Prompt,
    Prompts,
    ScopeResult,
    Summary,
)
from fimi_interprt_agent.pipeline.steps.support import report as support_report
from fimi_interprt_agent.pipeline.steps.support.steps import (
    KINDS,
    STATUSES,
    Candidate,
    Confirmed,
    Kind,
    MessageInfo,
    NarrativeStatus,
    Unit,
)

_NARRATIVES_FILE = "narratives.parquet"
_CLUSTERS_FILE = "clusters.parquet"
_TRACE_FILE = "trace.jsonl"
_SUMMARY_FILE = "summary.json"
_PHRASES_FILE = "attribution_phrases.txt"
_PLACEMENTS_FILE = "placements.parquet"
_MESSAGE_TOPICS_FILE = "message_topics.parquet"
_NARRATIVES_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("cluster_id", pa.string()),
        ("scope", pa.string()),
        ("round", pa.int64()),
        ("sentence", pa.string()),
        ("kind", pa.string()),
        ("kind_probability", pa.float64()),
        ("status", pa.string()),
        ("reason", pa.string()),
        ("covered_by", pa.string()),
        ("families", pa.int64()),
        ("unclustered", pa.int64()),
        ("messages", pa.int64()),
        ("disputing", pa.int64()),
        ("clusters", pa.int64()),
        ("sources", pa.int64()),
        ("earliest", pa.timestamp("us", tz="UTC")),
        ("share", pa.float64()),
        ("complete", pa.bool_()),
    ]
)
_CLUSTERS_SCHEMA = pa.schema(
    [
        ("cluster_id", pa.string()),
        ("scope", pa.string()),
        ("members", pa.int64()),
        ("families_read", pa.int64()),
        ("families_covered", pa.int64()),
        ("covered_share", pa.float64()),
        ("covered_share_framing", pa.float64()),
        ("covered_share_statement", pa.float64()),
        ("covered_share_event", pa.float64()),
        ("covered_share_unknown", pa.float64()),
        ("selected", pa.int64()),
        ("review", pa.int64()),
    ]
)

_KIND_BY_NAME: Mapping[str, Kind] = {k: k for k in KINDS}
_STATUS_BY_NAME: Mapping[str, NarrativeStatus] = {s: s for s in STATUSES}
_JUDGED_COLUMNS = ["id", "sentence", "kind", "status", "cluster_id"]
_CONFIRMED_COLUMNS = pa.schema(
    [
        ("families_confirmed", pa.int64()),
        ("messages_confirmed", pa.int64()),
        ("confirmed_share", pa.float64()),
    ]
)
_COVER_COLUMNS = pa.schema(
    [
        ("families_covered_confirmed", pa.int64()),
        ("covered_share_confirmed", pa.float64()),
    ]
)


def read_prompts(folder: Path) -> Prompts:
    """Return `propose.md` and the phrases of `attribution_phrases.txt` in `folder`."""
    return Prompts(
        propose=_read_prompt(folder, "propose"),
        attribution=_read_phrases(folder / _PHRASES_FILE),
    )


def _read_phrases(path: Path) -> tuple[steps.Phrase, ...]:
    if not path.is_file():
        raise ConfigError(f"no phrase list {path}; restore it from git")
    try:
        return steps.parse_phrases(path.read_text(encoding="utf-8"))
    except ValueError as err:
        raise ConfigError(f"{path}: {err}; fix that line") from err


def _read_prompt(folder: Path, name: str) -> Prompt:
    path = folder / f"{name}.md"
    if not path.is_file():
        raise ConfigError(f"no prompt {path}; restore it from git")
    content = path.read_bytes()
    return Prompt(
        name=name, text=content.decode("utf-8"), version=steps.version_of(content)
    )


def read_placements(folder: Path) -> Placements:
    """Return the topics and on-topic members of a `place-clusters` run folder.

    A cluster is kept when the run gave it a topic and did not drop it to a noise
    category or `other`. Rows with a null cluster id are texts in no cluster;
    those on a topic are grouped by their representative under that topic.

    Raises:
        DataError: A table is missing or lacks a column.
    """
    placed, topics_path = folder / _PLACEMENTS_FILE, folder / _MESSAGE_TOPICS_FILE
    for path in (placed, topics_path):
        if not path.is_file():
            raise DataError(
                f"no {path.name} in {folder}; point placements_dir at a "
                "place-clusters run folder"
            )
    loading.require_columns(placed, ["cluster_id", "outcome", "topic"])
    columns = ["cluster_id", "message_id", "representative_id", "topic", "on_topic"]
    loading.require_columns(topics_path, columns)
    rows = pq.read_table(placed, columns=["cluster_id", "outcome", "topic"]).to_pylist()
    members = pq.read_table(topics_path, columns=columns).to_pylist()
    families: dict[tuple[str, str], list[str]] = {}
    for m in members:
        if m["cluster_id"] is None and m["on_topic"] and m["topic"] is not None:
            key = (str(m["topic"]), str(m["representative_id"]))
            families.setdefault(key, []).append(str(m["message_id"]))
    unclustered: dict[str, list[Unit]] = {}
    for (topic, rep), ids in sorted(families.items()):
        unclustered.setdefault(topic, []).append(Unit(rep, tuple(sorted(ids))))
    return Placements(
        topics={
            str(r["cluster_id"]): str(r["topic"])
            for r in rows
            if r["topic"] is not None and r["outcome"] in ("placed", "unsure")
        },
        on_topic=frozenset(
            str(m["message_id"])
            for m in members
            if m["on_topic"] and m["cluster_id"] is not None
        ),
        unclustered={t: tuple(units) for t, units in unclustered.items()},
    )


def read_info(manifest: Manifest) -> dict[str, MessageInfo]:
    """Return each message's cluster, source and time; None where unknown."""
    part = manifest.messages
    columns = [part.id_column, part.cluster_column]
    extra = [c for c in (part.source_column, part.time_column) if c is not None]
    loading.require_columns(part.path, columns + extra)
    table = pq.read_table(part.path, columns=columns + extra)
    if part.time_column is not None:
        index = table.schema.get_field_index(part.time_column)
        table = table.set_column(
            index,
            part.time_column,
            table.column(part.time_column).cast(pa.timestamp("us", tz="UTC")),
        )
    info = {}
    for row in table.to_pylist():
        cluster = row[part.cluster_column]
        source = row[part.source_column] if part.source_column else None
        info[str(row[part.id_column])] = MessageInfo(
            cluster_id=None if cluster is None else str(cluster),
            source=None if source is None else str(source),
            time=row[part.time_column] if part.time_column else None,
        )
    return info


def write(
    results: Sequence[ScopeResult],
    clusters: Sequence[ClusterFigures],
    summary: Summary,
    run_dir: Path,
) -> None:
    """Write narratives, assignments, clusters, the trace and the summary."""
    rows = [
        _narrative_row(result, candidate)
        for result in results
        for candidate in result.candidates
    ]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=_NARRATIVES_SCHEMA),
        run_dir / _NARRATIVES_FILE,
    )
    units = [u for r in results for u in (*r.scope.units, *r.scope.unclustered)]
    support_report.write_assignments(
        [a for r in results for a in r.assignments],
        {u.representative_id: u.members for u in units},
        run_dir / support_report.ASSIGNMENTS_FILE,
        in_cluster={u.representative_id: u.cluster_id is not None for u in units},
    )
    pq.write_table(
        pa.Table.from_pylist([asdict(c) for c in clusters], schema=_CLUSTERS_SCHEMA),
        run_dir / _CLUSTERS_FILE,
    )
    with (run_dir / _TRACE_FILE).open("w", encoding="utf-8") as trace:
        for result in results:
            for record in result.trace:
                trace.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    text = json.dumps(asdict(summary), ensure_ascii=False, indent=2)
    (run_dir / _SUMMARY_FILE).write_text(text + "\n", encoding="utf-8")


def _narrative_row(result: ScopeResult, candidate: Candidate) -> dict[str, object]:
    judgement = result.judgements[candidate.id]
    figures = result.figures[candidate.id]
    return {
        "id": candidate.id,
        "cluster_id": candidate.cluster_id,
        "scope": candidate.scope,
        "round": candidate.round,
        "sentence": candidate.sentence,
        "kind": result.kind(candidate.id),
        "kind_probability": (
            result.kinds[candidate.id].probability
            if candidate.id in result.kinds
            else None
        ),
        "status": judgement.status,
        "reason": judgement.reason,
        "covered_by": judgement.covered_by,
        "families": figures.families,
        "unclustered": figures.unclustered,
        "messages": figures.messages,
        "disputing": figures.disputing,
        "clusters": figures.clusters,
        "sources": figures.sources,
        "earliest": figures.earliest,
        "share": figures.share,
        "complete": candidate.id not in result.incomplete,
    }


@frozen
class Judged:
    """A narrative as a naming run's table holds it; `cluster_id` None outside one."""

    id: str
    sentence: str
    kind: Kind
    status: NarrativeStatus
    cluster_id: str | None


def read_judged(folder: Path) -> list[Judged]:
    """Return the narratives of a naming run folder, in table order.

    Raises:
        DataError: The table is missing or lacks a column, or a kind or status
            is not one this version writes.
    """
    path = folder / _NARRATIVES_FILE
    if not path.is_file():
        raise DataError(
            f"no {_NARRATIVES_FILE} in {folder}; point narratives_dir at a "
            "name-clusters or interpret run folder"
        )
    loading.require_columns(path, _JUDGED_COLUMNS)
    judged = []
    for r in pq.read_table(path, columns=_JUDGED_COLUMNS).to_pylist():
        kind = _KIND_BY_NAME.get(str(r["kind"]))
        status = _STATUS_BY_NAME.get(str(r["status"]))
        if kind is None or status is None:
            raise DataError(
                f"{path}: narrative {r['id']} has kind {r['kind']} and status "
                f"{r['status']}; point narratives_dir at a run of this version"
            )
        cluster = r["cluster_id"]
        judged.append(
            Judged(
                id=str(r["id"]),
                sentence=str(r["sentence"]),
                kind=kind,
                status=status,
                cluster_id=None if cluster is None else str(cluster),
            )
        )
    return judged


def write_confirmed(
    folder: Path,
    confirmed: Mapping[str, Confirmed],
    *,
    unconfirmed: Collection[str],
) -> None:
    """Add the confirmed support to the narratives and move `unconfirmed` to review.

    Narratives not in `confirmed` get nulls; those in `unconfirmed` become
    `review` with the reason `unconfirmed`. Columns of the same names are
    replaced.
    """
    path = folder / _NARRATIVES_FILE
    table = pq.read_table(path)
    table = table.drop_columns(
        [n for n in _CONFIRMED_COLUMNS.names if n in table.column_names]
    )
    ids = [str(i) for i in table.column("id").to_pylist()]
    for name, value in (("status", "review"), ("reason", "unconfirmed")):
        column = [
            value if i in unconfirmed else old
            for i, old in zip(ids, table.column(name).to_pylist(), strict=True)
        ]
        index = table.schema.get_field_index(name)
        table = table.set_column(
            index, table.schema.field(index), pa.array(column, pa.string())
        )
    found = [confirmed.get(i) for i in ids]
    values = {
        "families_confirmed": [None if c is None else c.families for c in found],
        "messages_confirmed": [None if c is None else c.messages for c in found],
        "confirmed_share": [None if c is None else c.share for c in found],
    }
    for field in _CONFIRMED_COLUMNS:
        table = table.append_column(field, pa.array(values[field.name], field.type))
    pq.write_table(table, path)


def write_confirmed_cover(
    folder: Path,
    cover: Mapping[str | None, ConfirmedCover],
    judged: Sequence[Judged],
) -> tuple[int, int, int, int]:
    """Add each cluster's coverage on confirmed support and count its statuses again.

    Returns the families covered on confirmed support and those read, then the
    member messages covered and all members, over the clusters of the table.
    Columns of the same names are replaced.
    """
    path = folder / _CLUSTERS_FILE
    table = pq.read_table(path)
    table = table.drop_columns(
        [n for n in _COVER_COLUMNS.names if n in table.column_names]
    )
    ids = [str(i) for i in table.column("cluster_id").to_pylist()]
    members = table.column("members").to_pylist()
    read = table.column("families_read").to_pylist()
    for status in ("selected", "review"):
        counts = [
            sum(n.cluster_id == cid and n.status == status for n in judged)
            for cid in ids
        ]
        index = table.schema.get_field_index(status)
        table = table.set_column(
            index, table.schema.field(index), pa.array(counts, pa.int64())
        )
    none = ConfirmedCover(0, 0)
    found = [cover.get(cid, none) for cid in ids]
    values = {
        "families_covered_confirmed": [c.families for c in found],
        "covered_share_confirmed": [
            c.messages / m if m else None for c, m in zip(found, members, strict=True)
        ],
    }
    for field in _COVER_COLUMNS:
        table = table.append_column(field, pa.array(values[field.name], field.type))
    pq.write_table(table, path)
    return (
        sum(c.families for c in found),
        sum(read),
        sum(c.messages for c in found),
        sum(members),
    )


def add_to_summary(folder: Path, key: str, figures: AttrsInstance) -> None:
    """Add a stage's figures under `key` to the summary.json a naming run wrote."""
    path = folder / _SUMMARY_FILE
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary[key] = asdict(figures)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")

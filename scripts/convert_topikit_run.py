"""Convert one topikit run folder into this project's manifest form.

A topikit run (`runs/<run_name>/` of topikit) keeps its state in
`pipeline_checkpoint.json`: the resolved pipeline config and a record of every
artifact (name, file, and the rows of a table it covers). Steps link the messages
file, which the run preloads from outside the run folder, to their outputs through
columns named `<artifact name>:<artifact kind>`: `<embedding step>:embeddings`
holds `{"id": row}` of the embeddings array, `<clustering step>:clusters` holds
`{"id": cluster_id, "proba": ...}`.

This script reads the checkpoint, finds the embedding step (kind `sbert_embedding`)
and the last clustering step in the execution order (kind `hdbscan_clustering`),
and writes into the output folder:

- `messages.parquet`: `id`, `text` and `cluster_id`, one row per embedded message;
  `cluster_id` is null for noise (HDBSCAN's label -1) and for a message the
  clustering step did not see; and `source`, `time` and `url`, copied from the
  messages file's columns `--source-column`, `--time-column` and `--url-column`
  when it has them, and named in the manifest;
- `clusters.parquet`: `id` as a string, `size`, and `top_words` when a step added
  them;
- `embeddings.npz`: `ids` and float32 `vectors`, the embedding step's original
  vectors, matched to message ids through the link column;
- `manifest.json`, naming the embedding model and its revision.

Paths that the checkpoint records under the run's working directory are taken
relative to `run_dir`, so a run folder copied from another machine works. The
messages file lies outside the run folder: give `--messages` when it is not at its
recorded path. Each file is written through a `.part` file, so rerunning the script
replaces the output whole.

Run it with
`env -u VIRTUAL_ENV uv run python scripts/convert_topikit_run.py RUN_DIR OUTPUT_DIR
[--messages FILE] [--id-column id] [--run-id ID] [--source-column source]
[--time-column datetime] [--url-column url]`; relative paths are taken from
the repository root.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from attrs import frozen

from fimi_interprt_agent.paths import ROOT
from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.inputs.manifests.schema import (
    ClustersPart,
    EmbeddingsPart,
    Manifest,
    MessagesPart,
)

CHECKPOINT_FILE = "pipeline_checkpoint.json"
EMBEDDING_KIND = "sbert_embedding"
CLUSTERING_KIND = "hdbscan_clustering"
NOISE_LABEL = -1

type Record = dict[str, Any]


@frozen
class Messages:
    """The embedded messages in file order, with their cluster and vector row.

    `optional` maps `source`, `time` and `url`, those the messages file has, to
    their values.
    """

    ids: list[str]
    texts: list[str]
    cluster_ids: list[str | None]
    vector_rows: list[int]
    optional: dict[str, pa.ChunkedArray]


def main() -> None:
    """Parse the arguments and convert the run."""
    args = _parse_args()
    run_dir = _from_root(args.run_dir)
    output_dir = _from_root(args.output_dir)
    checkpoint = json.loads((run_dir / CHECKPOINT_FILE).read_text(encoding="utf-8"))
    working_dir = Path(checkpoint["working_dir"])
    pipeline = checkpoint["config"]["pipeline"]
    artifacts = checkpoint["artifact_manager"]

    embedding_step = _step_of_kind(pipeline, EMBEDDING_KIND, last=False)
    clustering_step = _step_of_kind(pipeline, CLUSTERING_KIND, last=True)
    revision = embedding_step.get("model_revision")
    if not revision:
        raise SystemExit("the embedding step names no model_revision")
    embeddings_record = _artifact(artifacts, "embeddings", embedding_step["name"])
    clusters_record = _artifact(artifacts, "clusters", clustering_step["name"])
    messages_record = _artifact(
        artifacts, "messages", embedding_step["input_artifacts"]["messages"]
    )
    messages_path = (
        _from_root(args.messages)
        if args.messages
        else _relocate(Path(messages_record["path"]), working_dir, run_dir)
    )
    messages = _read_messages(
        messages_path,
        messages_record,
        _artifact(
            artifacts, "messages", clustering_step["input_artifacts"]["messages"]
        ),
        embedding_link=f"{embeddings_record['name']}:embeddings",
        cluster_link=f"{clusters_record['name']}:clusters",
        id_column=args.id_column,
        optional_columns={
            "source": args.source_column,
            "time": args.time_column,
            "url": args.url_column,
        },
    )
    vectors = _vectors(embeddings_record, working_dir, run_dir, messages.vector_rows)
    clusters = _clusters_table(
        clusters_record, working_dir, run_dir, messages.cluster_ids
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    messages_table = pa.table(
        {
            "id": pa.array(messages.ids, pa.string()),
            "text": pa.array(messages.texts, pa.string()),
            "cluster_id": pa.array(messages.cluster_ids, pa.string()),
            **messages.optional,
        }
    )
    _write_parquet(messages_table, output_dir / "messages.parquet")
    _write_parquet(clusters, output_dir / "clusters.parquet")
    _write_npz(output_dir / "embeddings.npz", messages.ids, vectors)
    manifest_path = _write_manifest(
        output_dir,
        run_id=args.run_id or working_dir.name,
        model=embedding_step["model_name"],
        revision=revision,
        optional=tuple(messages.optional),
    )

    n_clustered = sum(cluster is not None for cluster in messages.cluster_ids)
    print(
        f"{manifest_path}: {len(messages.ids)} messages, {n_clustered} in "
        f"{clusters.num_rows} clusters, vectors {vectors.shape[0]}x{vectors.shape[1]}"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="topikit run folder")
    parser.add_argument("output_dir", type=Path, help="folder to write the manifest in")
    parser.add_argument(
        "--messages",
        type=Path,
        help="the run's messages file; default: the path its checkpoint records",
    )
    parser.add_argument(
        "--id-column", default="id", help="message id column of the messages file"
    )
    parser.add_argument(
        "--run-id",
        help="run_id of the manifest; default: the run name, the last part of the "
        "working directory the checkpoint records",
    )
    parser.add_argument("--source-column", default="source")
    parser.add_argument("--time-column", default="datetime")
    parser.add_argument("--url-column", default="url")
    return parser.parse_args()


def _read_messages(
    path: Path,
    embedded: Record,
    clustered: Record,
    *,
    embedding_link: str,
    cluster_link: str,
    id_column: str,
    optional_columns: dict[str, str],
) -> Messages:
    """Read the rows the embedding step saw, matched through the link columns.

    A row outside the clustering step's table, or labelled noise, gets no cluster.
    `optional_columns` maps `source`, `time` and `url` to their columns in the
    file; one the file lacks is left out.
    """
    if Path(clustered["path"]) != Path(embedded["path"]):
        raise SystemExit(
            "the clustering step read another messages file than the embedding "
            "step; this script handles one messages file"
        )
    text_column = embedded["text_column"]
    present = set(pq.read_schema(path).names)
    optional = {
        name: column for name, column in optional_columns.items() if column in present
    }
    table = pq.read_table(
        path,
        columns=[
            id_column,
            text_column,
            embedding_link,
            cluster_link,
            *optional.values(),
        ],
    )
    clustered_rows = set(_rows(clustered, table.num_rows))
    ids = table[id_column].to_pylist()
    texts = table[text_column].to_pylist()
    embedding_links: list[Record | None] = table[embedding_link].to_pylist()
    cluster_links: list[Record | None] = table[cluster_link].to_pylist()

    embedded_rows = _rows(embedded, table.num_rows)
    messages = Messages(
        ids=[],
        texts=[],
        cluster_ids=[],
        vector_rows=[],
        optional={
            name: table[column].take(embedded_rows) for name, column in optional.items()
        },
    )
    for row in embedded_rows:
        link = embedding_links[row]
        if link is None or link.get("id") is None:
            raise SystemExit(f"message row {row} has no link in {embedding_link}")
        messages.ids.append(str(ids[row]))
        messages.texts.append(texts[row])
        messages.vector_rows.append(int(link["id"]))
        cluster = cluster_links[row] if row in clustered_rows else None
        label = None if cluster is None else cluster.get("id")
        messages.cluster_ids.append(
            None if label is None or int(label) == NOISE_LABEL else str(int(label))
        )
    if len(set(messages.ids)) != len(messages.ids):
        raise SystemExit(f"column {id_column} of {path} repeats an id")
    return messages


def _write_manifest(
    output_dir: Path,
    *,
    run_id: str,
    model: str,
    revision: str,
    optional: tuple[str, ...],
) -> Path:
    manifest = Manifest(
        version=1,
        run_id=run_id,
        messages=MessagesPart(
            path=output_dir / "messages.parquet",
            id_column="id",
            text_column="text",
            cluster_column="cluster_id",
            source_column="source" if "source" in optional else None,
            time_column="time" if "time" in optional else None,
            url_column="url" if "url" in optional else None,
        ),
        clusters=ClustersPart(path=output_dir / "clusters.parquet", id_column="id"),
        embeddings=EmbeddingsPart(
            path=output_dir / "embeddings.npz", model=model, revision=revision
        ),
    )
    path = output_dir / "manifest.json"
    part = path.with_name(path.name + ".part")
    loading.write(manifest, part)
    part.replace(path)
    return path


def _from_root(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _relocate(path: Path, working_dir: Path, run_dir: Path) -> Path:
    """Map a path recorded under the run's working directory into `run_dir`."""
    return (
        run_dir / path.relative_to(working_dir)
        if path.is_relative_to(working_dir)
        else path
    )


def _step_of_kind(pipeline: Record, kind: str, *, last: bool) -> Record:
    """Return the first or last enabled step of `kind` in the execution order."""
    steps = [
        pipeline["steps"][key]
        for key in pipeline["execution_order"]
        if pipeline["steps"][key].get("kind") == kind
        and pipeline["steps"][key].get("enabled", True)
    ]
    if not steps:
        raise SystemExit(f"the run has no enabled step of kind {kind}")
    return steps[-1] if last else steps[0]


def _artifact(artifacts: dict[str, list[Record]], kind: str, name: str) -> Record:
    """Return the newest artifact record of `kind` named `name`, as topikit does."""
    for record in reversed(artifacts.get(kind, [])):
        if record["name"] == name:
            return record
    raise SystemExit(f"the checkpoint has no {kind} artifact named {name}")


def _rows(record: Record, n_rows: int) -> list[int]:
    """Return the file rows a table artifact covers; no `indices`: every row."""
    indices = record.get("indices")
    return list(range(n_rows)) if indices is None else sorted(indices)


def _vectors(
    record: Record, working_dir: Path, run_dir: Path, rows: list[int]
) -> np.ndarray:
    """Return the embeddings the links name, in the order of `rows`."""
    data = np.load(_relocate(Path(record["path"]), working_dir, run_dir))
    if record.get("indices") is not None:
        data = data[record["indices"]]
    if rows and (min(rows) < 0 or max(rows) >= len(data)):
        raise SystemExit(f"a link names a row outside the {len(data)} embeddings")
    return np.asarray(data[rows], dtype=np.float32)


def _clusters_table(
    record: Record, working_dir: Path, run_dir: Path, cluster_ids: list[str | None]
) -> pa.Table:
    """Return `id`, `size` and any `top_words` of each cluster that is not noise."""
    raw = pq.read_table(_relocate(Path(record["path"]), working_dir, run_dir))
    if record.get("indices") is not None:
        raw = raw.take(sorted(record["indices"]))
    labels = [int(label) for label in raw["cluster_id"].to_pylist()]
    keep = [i for i, label in enumerate(labels) if label != NOISE_LABEL]
    members = Counter(cluster for cluster in cluster_ids if cluster is not None)
    ids = [str(labels[i]) for i in keep]
    if set(ids) != set(members):
        raise SystemExit("the clusters table and the message links name other clusters")
    columns: dict[str, pa.Array] = {
        "id": pa.array(ids, pa.string()),
        "size": pa.array([members[cluster] for cluster in ids], pa.int64()),
    }
    if "count" in raw.column_names:
        counts = raw["count"].to_pylist()
        if any(counts[i] != members[str(labels[i])] for i in keep):
            raise SystemExit("the clusters table counts other members than the links")
    words = [name for name in raw.column_names if name.endswith(":top_words")]
    if words:
        columns["top_words"] = raw[words[-1]].take(keep).combine_chunks()
    return pa.table(columns)


def _write_parquet(table: pa.Table, path: Path) -> None:
    part = path.with_name(path.name + ".part")
    pq.write_table(table, part)
    part.replace(path)


def _write_npz(path: Path, ids: list[str], vectors: np.ndarray) -> None:
    part = path.with_name(path.name + ".part")
    # An open file: given a path, `np.savez` would append .npz to it.
    with part.open("wb") as file:
        np.savez(file, ids=np.array(ids, dtype=np.str_), vectors=vectors)
    part.replace(path)


if __name__ == "__main__":
    main()

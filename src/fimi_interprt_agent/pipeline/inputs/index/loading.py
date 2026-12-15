"""Load a manifest's messages, or its chunks, and their embeddings into an index."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import structlog

from nuikit.errors import ConfigError, DataError

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.index.search import ChunkIndex, MessageIndex
from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.inputs.manifests.schema import Manifest

log = structlog.stdlib.get_logger()


def load(manifest: Manifest) -> MessageIndex:
    """Return the index of the run: every message that has a vector.

    A message in a cluster without a vector is a DataError; one in no cluster and
    without a vector is left out; a vector with no message row is ignored.
    """
    part = manifest.messages
    loading.require_columns(part.path, [part.id_column, part.cluster_column])
    table = pq.read_table(part.path, columns=[part.id_column, part.cluster_column])
    return _index(
        [str(value) for value in table.column(part.id_column).to_pylist()],
        [
            None if value is None else str(value)
            for value in table.column(part.cluster_column).to_pylist()
        ],
        npz_path=manifest.embeddings.path,
        run_id=manifest.run_id,
        noun="messages",
    )


def load_chunks(manifest: Manifest) -> ChunkIndex:
    """Return the index of the run's chunks, as `load` builds one for messages.

    Raises:
        ConfigError: The manifest has no chunks part.
        DataError: A column is missing, a chunk's parent is no message of the
            run, or a chunk in a cluster has no vector.
    """
    part = manifest.chunks
    if part is None:
        raise ConfigError(
            f"the manifest of run {manifest.run_id} has no chunks part; add one "
            "that names the chunks table and its embeddings, or set "
            "chunk_naming.enabled=false"
        )
    columns = [part.id_column, part.parent_column, part.cluster_column]
    loading.require_columns(part.path, [*columns, part.text_column])
    table = pq.read_table(part.path, columns=columns)
    chunk_ids = [str(value) for value in table.column(part.id_column).to_pylist()]
    parents = [str(value) for value in table.column(part.parent_column).to_pylist()]
    messages = manifest.messages
    known = {
        str(value)
        for value in pq.read_table(messages.path, columns=[messages.id_column])
        .column(messages.id_column)
        .to_pylist()
    }
    orphans = sum(parent not in known for parent in parents)
    if orphans:
        raise DataError(
            f"{orphans} chunks of {part.path} name a parent that is no message of "
            f"{messages.path}; point chunks.parent_column at the id of the message "
            "each chunk was cut from"
        )
    index = _index(
        chunk_ids,
        [
            None if value is None else str(value)
            for value in table.column(part.cluster_column).to_pylist()
        ],
        npz_path=part.embeddings.path,
        run_id=manifest.run_id,
        noun="chunks",
    )
    parent_of = dict(zip(chunk_ids, parents, strict=True))
    return ChunkIndex(index, {i: parent_of[i] for i in index.ids})


def _index(
    ids: list[str],
    clusters: list[str | None],
    *,
    npz_path: Path,
    run_id: str,
    noun: str,
) -> MessageIndex:
    """Return the index of `ids` with the vectors of `npz_path` that pair with them."""
    with np.load(npz_path, allow_pickle=False) as data:
        if "ids" not in data or "vectors" not in data:
            raise DataError(
                f"{npz_path} must hold arrays ids and vectors; "
                "write the embeddings again with both"
            )
        vector_ids, vectors = data["ids"], data["vectors"]
    if vectors.ndim != 2 or len(vector_ids) != vectors.shape[0]:
        raise DataError(
            f"ids {vector_ids.shape} and vectors {vectors.shape} in {npz_path} "
            "do not pair up; write vectors as n by d with one id per row"
        )

    row_of = {vector_id: row for row, vector_id in enumerate(vector_ids.tolist())}
    kept = [
        (item, cluster, row_of[item])
        for item, cluster in zip(ids, clusters, strict=True)
        if item in row_of
    ]
    absent = sum(
        1
        for item, cluster in zip(ids, clusters, strict=True)
        if cluster is not None and item not in row_of
    )
    if absent:
        raise DataError(
            f"{absent} {noun} belong to a cluster but have no vector in {npz_path}; "
            f"embed those {noun} or drop them from their table"
        )
    ignored = len(row_of) - len({item for item, _, _ in kept})
    if ignored:
        log.warning("vectors_without_row_ignored", count=ignored, rows=noun)

    try:
        return search.build(
            [item for item, _, _ in kept],
            vectors[[row for _, _, row in kept]],
            [cluster for _, cluster, _ in kept],
        )
    except ValueError as err:
        raise DataError(
            f"the {noun} of run {run_id} cannot be indexed: {err}; "
            f"fix the {noun} table or its embeddings file"
        ) from err

"""Load a manifest's messages and embeddings into a message index."""

import numpy as np
import pyarrow.parquet as pq
import structlog

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.index.search import MessageIndex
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
    message_ids = [str(value) for value in table.column(part.id_column).to_pylist()]
    clusters = [
        None if value is None else str(value)
        for value in table.column(part.cluster_column).to_pylist()
    ]

    npz_path = manifest.embeddings.path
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
        (message_id, cluster, row_of[message_id])
        for message_id, cluster in zip(message_ids, clusters, strict=True)
        if message_id in row_of
    ]
    absent = sum(
        1
        for message_id, cluster in zip(message_ids, clusters, strict=True)
        if cluster is not None and message_id not in row_of
    )
    if absent:
        raise DataError(
            f"{absent} messages belong to a cluster but have no vector in {npz_path}; "
            "embed those messages or drop them from the messages table"
        )
    ignored = len(row_of) - len({message_id for message_id, _, _ in kept})
    if ignored:
        log.warning("vectors_without_message_ignored", count=ignored)

    try:
        return search.build(
            [message_id for message_id, _, _ in kept],
            vectors[[row for _, _, row in kept]],
            [cluster for _, cluster, _ in kept],
        )
    except ValueError as err:
        raise DataError(
            f"the run {manifest.run_id} cannot be indexed: {err}; "
            "fix the messages table or the embeddings file"
        ) from err

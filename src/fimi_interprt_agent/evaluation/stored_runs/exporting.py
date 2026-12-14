"""Turn a stored run into a manifest with its messages, clusters and embeddings."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from fimi_interprt_agent.evaluation.stored_runs.model import Cluster
from fimi_interprt_agent.evaluation.stored_runs.selection import Export
from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.inputs.manifests.schema import (
    ClustersPart,
    EmbeddingsPart,
    Manifest,
    MessagesPart,
)

_MESSAGES_FILE = "messages.parquet"
_CLUSTERS_FILE = "clusters.parquet"
_EMBEDDINGS_FILE = "embeddings.npz"
_MANIFEST_FILE = "manifest.json"


def write(
    exported: Export,
    vectors: NDArray[np.float32],
    run_dir: Path,
    *,
    model: str,
    revision: str,
) -> Path:
    """Write the three files and the manifest into `run_dir`; return the manifest path.

    `vectors` holds one row per message of `exported`, in its order.
    """
    if vectors.shape[0] != len(exported.message_ids):
        raise ValueError(
            f"{vectors.shape[0]} vectors for {len(exported.message_ids)} messages"
        )
    messages = pa.table(
        {
            "id": pa.array(exported.message_ids, pa.string()),
            "text": pa.array(exported.texts, pa.string()),
            "cluster_id": pa.array(exported.cluster_ids, pa.string()),
            "source": pa.array(exported.sources, pa.string()),
            "time": pa.array(exported.times, pa.timestamp("ns", tz="UTC")),
            "url": pa.array(exported.urls, pa.string()),
        }
    )
    pq.write_table(messages, run_dir / _MESSAGES_FILE)
    pq.write_table(_clusters_table(exported.clusters), run_dir / _CLUSTERS_FILE)
    np.savez(
        run_dir / _EMBEDDINGS_FILE,
        ids=np.array(exported.message_ids, dtype=np.str_),
        vectors=np.asarray(vectors, dtype=np.float32),
    )
    manifest = Manifest(
        version=1,
        run_id=exported.run_id,
        messages=MessagesPart(
            path=run_dir / _MESSAGES_FILE,
            id_column="id",
            text_column="text",
            cluster_column="cluster_id",
            source_column="source",
            time_column="time",
            url_column="url",
        ),
        clusters=ClustersPart(path=run_dir / _CLUSTERS_FILE, id_column="id"),
        embeddings=EmbeddingsPart(
            path=run_dir / _EMBEDDINGS_FILE, model=model, revision=revision
        ),
    )
    path = run_dir / _MANIFEST_FILE
    loading.write(manifest, path)
    return path


def _clusters_table(clusters: Sequence[Cluster]) -> pa.Table:
    return pa.table(
        {
            "id": pa.array([c.id for c in clusters], pa.string()),
            "number": pa.array([c.number for c in clusters], pa.int64()),
            "narrative": pa.array([c.narrative for c in clusters], pa.string()),
            "topic_code": pa.array([c.topic_code for c in clusters], pa.string()),
            "subtopic_code": pa.array([c.subtopic_code for c in clusters], pa.string()),
        }
    )

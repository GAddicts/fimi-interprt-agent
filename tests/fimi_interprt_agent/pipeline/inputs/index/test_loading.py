"""Loading builds an index from a manifest's messages and embeddings."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nuikit.errors import ConfigError, DataError

from fimi_interprt_agent.pipeline.inputs.index import loading, search
from fimi_interprt_agent.pipeline.inputs.manifests.schema import Manifest


def _manifest(
    folder: Path, *, message_ids: list[str], clusters: list[str | None], ids: list[str]
) -> Manifest:
    pq.write_table(
        pa.table(
            {
                "id": message_ids,
                "text": [""] * len(message_ids),
                "cluster_id": pa.array(clusters, pa.string()),
            }
        ),
        folder / "messages.parquet",
    )
    np.savez(
        folder / "embeddings.npz",
        ids=np.array(ids),
        vectors=np.arange(1, 2 * len(ids) + 1, dtype=np.float32).reshape(-1, 2),
    )
    return Manifest.model_validate(
        {
            "version": 1,
            "run_id": "r",
            "messages": {
                "path": folder / "messages.parquet",
                "id_column": "id",
                "text_column": "text",
                "cluster_column": "cluster_id",
            },
            "clusters": {"path": folder / "clusters.parquet", "id_column": "id"},
            "embeddings": {
                "path": folder / "embeddings.npz",
                "model": "m",
                "revision": "abc",
            },
        }
    )


def test_load_builds_an_index_with_clusters(tmp_path):
    manifest = _manifest(
        tmp_path, message_ids=["a", "b"], clusters=["x", None], ids=["a", "b"]
    )

    index = loading.load(manifest)

    assert index.ids == ("a", "b")
    assert search.members(index, "x") == ("a",)


def test_clustered_message_without_vector_raises_data_error_with_count(tmp_path):
    manifest = _manifest(
        tmp_path, message_ids=["a", "b", "c"], clusters=["x", "x", None], ids=["a"]
    )

    with pytest.raises(DataError, match="1 messages belong to a cluster"):
        loading.load(manifest)


def test_unclustered_message_without_vector_is_left_out(tmp_path):
    manifest = _manifest(
        tmp_path, message_ids=["a", "b"], clusters=["x", None], ids=["a"]
    )

    assert loading.load(manifest).ids == ("a",)


def test_vector_without_message_is_ignored(tmp_path):
    manifest = _manifest(
        tmp_path, message_ids=["a"], clusters=["x"], ids=["a", "ghost"]
    )

    assert loading.load(manifest).ids == ("a",)


def _with_chunks(manifest: Manifest, folder: Path, parents: list[str]) -> Manifest:
    ids = [f"k{i}" for i in range(len(parents))]
    pq.write_table(
        pa.table(
            {
                "id": ids,
                "parent": parents,
                "text": ["t"] * len(ids),
                "cluster": ["c"] * len(ids),
            }
        ),
        folder / "chunks.parquet",
    )
    np.savez(
        folder / "chunk_embeddings.npz",
        ids=np.array(ids),
        vectors=np.ones((len(ids), 3), dtype=np.float32),
    )
    return Manifest.model_validate(
        {
            **manifest.model_dump(),
            "chunks": {
                "path": folder / "chunks.parquet",
                "id_column": "id",
                "parent_column": "parent",
                "text_column": "text",
                "cluster_column": "cluster",
                "embeddings": {
                    "path": folder / "chunk_embeddings.npz",
                    "model": "m",
                    "revision": "abc",
                },
            },
        }
    )


def test_load_chunks_indexes_the_chunks_with_their_parent_messages(tmp_path):
    manifest = _manifest(
        tmp_path, message_ids=["a", "b"], clusters=["x", None], ids=["a"]
    )

    chunks = loading.load_chunks(_with_chunks(manifest, tmp_path, ["a", "b", "b"]))

    assert chunks.index.ids == ("k0", "k1", "k2")
    assert search.members(chunks.index, "c") == ("k0", "k1", "k2")
    assert dict(chunks.parents) == {"k0": "a", "k1": "b", "k2": "b"}


def test_a_chunk_whose_parent_is_no_message_is_a_data_error(tmp_path):
    manifest = _manifest(tmp_path, message_ids=["a"], clusters=["x"], ids=["a"])

    with pytest.raises(DataError, match="1 chunks"):
        loading.load_chunks(_with_chunks(manifest, tmp_path, ["a", "z"]))


def test_load_chunks_without_a_chunks_part_is_a_config_error(tmp_path):
    manifest = _manifest(tmp_path, message_ids=["a"], clusters=["x"], ids=["a"])

    with pytest.raises(ConfigError, match=r"chunk_naming\.enabled=false"):
        loading.load_chunks(manifest)

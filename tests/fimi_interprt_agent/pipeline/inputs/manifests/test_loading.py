"""Manifests round-trip, refuse what leaves the root and key a job by its files."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.inputs.manifests.schema import Manifest


def _manifest_dict() -> dict:
    return {
        "version": 1,
        "run_id": "r1",
        "messages": {
            "path": "messages.parquet",
            "id_column": "id",
            "text_column": "text",
            "cluster_column": "cluster_id",
        },
        "clusters": {"path": "clusters.parquet", "id_column": "id"},
        "embeddings": {"path": "embeddings.npz", "model": "m", "revision": "abc"},
    }


def _make_run(folder: Path, raw: dict | None = None) -> Path:
    pq.write_table(
        pa.table({"id": ["a", "b"], "text": ["x", "y"], "cluster_id": ["c", None]}),
        folder / "messages.parquet",
    )
    pq.write_table(pa.table({"id": ["c"]}), folder / "clusters.parquet")
    np.savez(
        folder / "embeddings.npz",
        ids=np.array(["a", "b"]),
        vectors=np.ones((2, 3), dtype=np.float32),
    )
    path = folder / "manifest.json"
    path.write_text(json.dumps(raw or _manifest_dict()), encoding="utf-8")
    return path


def test_manifest_round_trips_through_write_and_read(tmp_path):
    path = _make_run(tmp_path)
    manifest = loading.read(path, root=tmp_path)

    loading.write(manifest, tmp_path / "again.json")
    again = loading.read(tmp_path / "again.json", root=tmp_path)

    assert again == manifest
    written = json.loads((tmp_path / "again.json").read_text(encoding="utf-8"))
    assert written["messages"]["path"] == "messages.parquet"


def test_a_message_with_a_null_cluster_id_is_in_no_cluster(tmp_path):
    manifest = loading.read(_make_run(tmp_path), root=tmp_path)

    assert loading.unclustered(manifest) == ("b",)


def test_source_time_and_url_columns_round_trip(tmp_path):
    raw = _manifest_dict()
    raw["messages"] |= {
        "source_column": "source",
        "time_column": "time",
        "url_column": "url",
    }
    manifest = loading.read(_make_run(tmp_path, raw), root=tmp_path)

    loading.write(manifest, tmp_path / "again.json")
    again = loading.read(tmp_path / "again.json", root=tmp_path)

    assert (
        again.messages.source_column,
        again.messages.time_column,
        again.messages.url_column,
    ) == ("source", "time", "url")


def test_manifest_without_source_time_and_url_columns_names_none(tmp_path):
    manifest = loading.read(_make_run(tmp_path), root=tmp_path)

    assert (
        manifest.messages.source_column,
        manifest.messages.time_column,
        manifest.messages.url_column,
    ) == (None, None, None)


def test_read_resolves_paths_to_absolute_files(tmp_path):
    manifest = loading.read(_make_run(tmp_path), root=tmp_path)

    assert manifest.embeddings.path == (tmp_path / "embeddings.npz").resolve()


def test_unknown_key_is_refused(tmp_path):
    raw = _manifest_dict() | {"surprise": 1}

    with pytest.raises(DataError, match="surprise"):
        loading.read(_make_run(tmp_path, raw), root=tmp_path)


def test_invalid_json_is_refused(tmp_path):
    path = _make_run(tmp_path)
    path.write_text("{", encoding="utf-8")

    with pytest.raises(DataError, match="not valid JSON"):
        loading.read(path, root=tmp_path)


def test_absolute_path_outside_root_is_refused(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.parquet"
    raw = _manifest_dict()
    raw["clusters"]["path"] = str(outside)
    path = _make_run(root, raw)
    pq.write_table(pa.table({"id": ["c"]}), outside)

    with pytest.raises(DataError, match="outside"):
        loading.read(path, root=root)


def test_dotdot_path_outside_root_is_refused(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    pq.write_table(pa.table({"id": ["c"]}), tmp_path / "up.parquet")
    raw = _manifest_dict()
    raw["clusters"]["path"] = "../up.parquet"

    with pytest.raises(DataError, match="outside"):
        loading.read(_make_run(root, raw), root=root)


def test_symlink_pointing_outside_root_is_refused(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    pq.write_table(pa.table({"id": ["c"]}), tmp_path / "real.parquet")
    path = _make_run(root)
    (root / "clusters.parquet").unlink()
    (root / "clusters.parquet").symlink_to(tmp_path / "real.parquet")

    with pytest.raises(DataError, match="outside"):
        loading.read(path, root=root)


def test_missing_file_is_refused(tmp_path):
    path = _make_run(tmp_path)
    (tmp_path / "embeddings.npz").unlink()

    with pytest.raises(DataError, match="does not exist"):
        loading.read(path, root=tmp_path)


def test_fingerprints_report_rows_and_schema_without_reading_data(tmp_path):
    manifest = loading.read(_make_run(tmp_path), root=tmp_path)

    found = loading.fingerprints(manifest)

    assert found.messages.rows == 2
    assert ("cluster_id", "string") in found.messages.columns
    assert found.embeddings.rows == 2
    assert ("vectors", "float32 [2, 3]") in found.embeddings.columns


def _key(manifest: Manifest, extra: dict[str, str] | None = None) -> str:
    return loading.job_key(
        manifest, loading.fingerprints(manifest), extra=extra or {"taxonomy": "t1"}
    )


def test_job_key_is_stable_for_equal_inputs(tmp_path):
    manifest = loading.read(_make_run(tmp_path), root=tmp_path)

    assert _key(manifest) == _key(manifest)


def test_job_key_changes_when_a_file_changes(tmp_path):
    manifest = loading.read(_make_run(tmp_path), root=tmp_path)
    before = _key(manifest)

    pq.write_table(
        pa.table({"id": ["a", "b", "c"], "text": ["x"] * 3, "cluster_id": [None] * 3}),
        tmp_path / "messages.parquet",
    )

    assert _key(manifest) != before


def test_job_key_changes_when_extra_changes(tmp_path):
    manifest = loading.read(_make_run(tmp_path), root=tmp_path)

    assert _key(manifest, {"taxonomy": "t1"}) != _key(manifest, {"taxonomy": "t2"})


def _chunked(folder: Path) -> Path:
    raw = _manifest_dict()
    raw["chunks"] = {
        "path": "chunks.parquet",
        "id_column": "id",
        "parent_column": "message_id",
        "text_column": "text",
        "cluster_column": "cluster",
        "embeddings": {"path": "chunk_embeddings.npz", "model": "m", "revision": "c"},
    }
    path = _make_run(folder, raw)
    pq.write_table(
        pa.table({"id": ["k"], "message_id": ["a"], "text": ["x"], "cluster": ["c"]}),
        folder / "chunks.parquet",
    )
    np.savez(
        folder / "chunk_embeddings.npz",
        ids=np.array(["k"]),
        vectors=np.ones((1, 3), dtype=np.float32),
    )
    return path


def test_a_chunks_part_round_trips_with_its_paths_resolved_and_relative(tmp_path):
    manifest = loading.read(_chunked(tmp_path), root=tmp_path)

    loading.write(manifest, tmp_path / "again.json")
    again = loading.read(tmp_path / "again.json", root=tmp_path)

    assert again == manifest
    assert manifest.chunks is not None
    assert manifest.chunks.embeddings.path == (tmp_path / "chunk_embeddings.npz")
    written = json.loads((tmp_path / "again.json").read_text(encoding="utf-8"))
    assert written["chunks"]["path"] == "chunks.parquet"
    assert written["chunks"]["embeddings"]["path"] == "chunk_embeddings.npz"


def test_a_manifest_without_chunks_is_written_without_the_key(tmp_path):
    manifest = loading.read(_make_run(tmp_path), root=tmp_path)

    loading.write(manifest, tmp_path / "again.json")

    assert "chunks" not in json.loads((tmp_path / "again.json").read_text("utf-8"))


def test_a_missing_chunk_embeddings_file_is_refused(tmp_path):
    path = _chunked(tmp_path)
    (tmp_path / "chunk_embeddings.npz").unlink()

    with pytest.raises(DataError, match=r"chunks\.embeddings"):
        loading.read(path, root=tmp_path)


def test_job_key_leaves_out_where_the_chunk_files_lie(tmp_path):
    manifest = loading.read(_chunked(tmp_path), root=tmp_path)
    assert manifest.chunks is not None
    moved = manifest.model_copy(
        update={
            "chunks": manifest.chunks.model_copy(
                update={"path": tmp_path / "elsewhere.parquet"}
            )
        }
    )

    assert loading.job_key(moved, loading.fingerprints(manifest), extra={}) == (
        loading.job_key(manifest, loading.fingerprints(manifest), extra={})
    )

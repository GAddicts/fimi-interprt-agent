"""Read, write and fingerprint manifests; the only file access of this domain."""

import hashlib
import json
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from attrs import asdict, frozen
from pydantic import ValidationError

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.manifests.schema import Manifest

_PARTS = ("messages", "clusters", "embeddings")


@frozen
class Fingerprint:
    """What identifies a file's content without reading its data.

    `rows` is a table's row count or the length of the NPZ's `ids`; `columns` pairs
    a table's column names with their types, or the NPZ's two arrays with the dtype
    and shape of each.
    """

    size_bytes: int
    mtime_ns: int
    rows: int
    columns: tuple[tuple[str, str], ...]


@frozen
class Fingerprints:
    """The fingerprints of a manifest's three files."""

    messages: Fingerprint
    clusters: Fingerprint
    embeddings: Fingerprint


def read(path: Path, *, root: Path) -> Manifest:
    """Return the manifest in `path` with every path made absolute and checked.

    A path must exist and lie inside `root` once symlinks are resolved.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        manifest = Manifest.model_validate(raw)
    except OSError as err:
        raise DataError(
            f"cannot read the manifest {path}: {err.strerror}; "
            "point the command at an existing manifest file"
        ) from err
    except json.JSONDecodeError as err:
        raise DataError(
            f"the manifest {path} is not valid JSON ({err.msg}, line {err.lineno}); "
            "fix the file or write it again"
        ) from err
    except ValidationError as err:
        raise DataError(
            f"the manifest {path} is invalid: {_describe(err)}; "
            "fix the file to match the manifest format"
        ) from err

    resolved_root = root.resolve()
    resolved = {name: _resolve(manifest, name, path, resolved_root) for name in _PARTS}
    return manifest.model_copy(
        update={
            name: getattr(manifest, name).model_copy(update={"path": file})
            for name, file in resolved.items()
        }
    )


def write(manifest: Manifest, path: Path) -> None:
    """Write `manifest` to `path`; paths inside the folder of `path` become relative."""
    data = manifest.model_dump(mode="json")
    folder = path.parent
    for name in _PARTS:
        file = Path(data[name]["path"])
        if file.is_absolute() and file.is_relative_to(folder):
            data[name]["path"] = file.relative_to(folder).as_posix()
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def fingerprints(manifest: Manifest) -> Fingerprints:
    """Return the fingerprint of the messages, clusters and embeddings files.

    Reads parquet footers and the NPZ's array headers, never the data.
    """
    return Fingerprints(
        messages=_table_fingerprint(manifest.messages.path),
        clusters=_table_fingerprint(manifest.clusters.path),
        embeddings=_npz_fingerprint(manifest.embeddings.path),
    )


def job_key(
    manifest: Manifest,
    fingerprints: Fingerprints,
    *,
    extra: Mapping[str, str],
) -> str:
    """Return the sha256 hex digest of the manifest, its fingerprints and `extra`.

    The files' locations are left out, so the same run moved gives the same key.
    """
    described = manifest.model_dump(mode="json")
    for name in _PARTS:
        del described[name]["path"]
    canonical = {
        "manifest": described,
        "fingerprints": {
            name: {
                "size_bytes": item.size_bytes,
                "mtime_ns": item.mtime_ns,
                "rows": item.rows,
                "columns": [list(column) for column in item.columns],
            }
            for name, item in asdict(fingerprints, recurse=False).items()
        },
        "extra": dict(extra),
    }
    text = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def unclustered(manifest: Manifest) -> tuple[str, ...]:
    """Return the ids of the messages in no cluster, whose cluster id is null, sorted.

    Raises:
        DataError: The messages table lacks the id or cluster column.
    """
    part = manifest.messages
    require_columns(part.path, [part.id_column, part.cluster_column])
    table = pq.read_table(part.path, columns=[part.id_column, part.cluster_column])
    return tuple(
        sorted(
            str(message_id)
            for message_id, cluster in zip(
                table.column(part.id_column).to_pylist(),
                table.column(part.cluster_column).to_pylist(),
                strict=True,
            )
            if cluster is None
        )
    )


def require_columns(path: Path, columns: Sequence[str]) -> None:
    """Check that the parquet table `path` has every one of `columns`.

    Raises:
        DataError: A column is missing.
    """
    present = set(pq.read_schema(path).names)
    for column in columns:
        if column not in present:
            raise DataError(
                f"column {column} is missing from {path}; "
                "add it to the table or fix the setting that names it"
            )


def _describe(err: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
        for item in err.errors()
    )


def _resolve(manifest: Manifest, name: str, manifest_path: Path, root: Path) -> Path:
    declared = getattr(manifest, name).path
    file = (manifest_path.parent / declared).resolve()
    if not file.is_relative_to(root):
        raise DataError(
            f"the {name} path {declared} in {manifest_path} resolves to {file}, "
            f"outside {root}; keep the run's files inside that folder"
        )
    if not file.is_file():
        raise DataError(
            f"the {name} file {file} does not exist; "
            f"fix the {name} path in {manifest_path} or restore the file"
        )
    return file


def _table_fingerprint(path: Path) -> Fingerprint:
    stat = path.stat()
    parquet = pq.ParquetFile(path)
    return Fingerprint(
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        rows=parquet.metadata.num_rows,
        columns=tuple((field.name, str(field.type)) for field in parquet.schema_arrow),
    )


def _npz_fingerprint(path: Path) -> Fingerprint:
    stat = path.stat()
    headers = {name: _npz_header(path, name) for name in ("ids", "vectors")}
    return Fingerprint(
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        rows=headers["ids"][0][0],
        columns=tuple(
            (name, f"{dtype} {list(shape)}") for name, (shape, dtype) in headers.items()
        ),
    )


def _npz_header(path: Path, name: str) -> tuple[tuple[int, ...], str]:
    """Return the shape and dtype of array `name` from its .npy header."""
    try:
        with zipfile.ZipFile(path) as archive, archive.open(f"{name}.npy") as member:
            version = np.lib.format.read_magic(member)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(member)
            else:
                shape, _, dtype = np.lib.format.read_array_header_2_0(member)
    except (OSError, KeyError, ValueError) as err:
        raise DataError(
            f"cannot read array {name} from {path}; "
            "write the embeddings as an NPZ with arrays ids and vectors"
        ) from err
    return shape, str(dtype)

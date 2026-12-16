"""Read a run's message and chunk texts, and write its sample sets and figures."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from attrs import asdict

from fimi_interprt_agent.pipeline.inputs.manifests import loading
from fimi_interprt_agent.pipeline.inputs.manifests.schema import Manifest
from fimi_interprt_agent.pipeline.steps.sampling.figures import Figures
from fimi_interprt_agent.pipeline.steps.sampling.sets import SET_NAMES, SampleSets

_SAMPLES_FILE = "samples.parquet"
_FIGURES_FILE = "sampling.json"


def read_texts(manifest: Manifest) -> Mapping[str, str]:
    """Return the text of every message in the run; a null text becomes empty."""
    part = manifest.messages
    return _column(part.path, part.id_column, part.text_column)


def read_chunk_texts(manifest: Manifest) -> Mapping[str, str]:
    """Return the text of every chunk in the run; empty without a chunks part."""
    part = manifest.chunks
    if part is None:
        return {}
    return _column(part.path, part.id_column, part.text_column)


def read_titles(manifest: Manifest) -> Mapping[str, str]:
    """Return the title of every message; empty without `title_column`."""
    part = manifest.messages
    if part.title_column is None:
        return {}
    return _column(part.path, part.id_column, part.title_column)


def _column(path: Path, id_column: str, column: str) -> dict[str, str]:
    """Return a table's `column` by id; a null value becomes empty."""
    loading.require_columns(path, [id_column, column])
    table = pq.read_table(path, columns=[id_column, column])
    return {
        str(row_id): "" if value is None else str(value)
        for row_id, value in zip(
            table.column(id_column).to_pylist(),
            table.column(column).to_pylist(),
            strict=True,
        )
    }


def write(samples: Sequence[SampleSets], figures: Figures, run_dir: Path) -> None:
    """Write samples.parquet, one row per set member, and sampling.json."""
    rows = [
        {"cluster_id": s.cluster_id, "set": name, "message_id": m, "position": p}
        for s in samples
        for name in SET_NAMES
        for p, m in enumerate(getattr(s, name))
    ]
    schema = pa.schema(
        [
            ("cluster_id", pa.string()),
            ("set", pa.string()),
            ("message_id", pa.string()),
            ("position", pa.int32()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), run_dir / _SAMPLES_FILE)
    text = json.dumps(asdict(figures), ensure_ascii=False, indent=2)
    (run_dir / _FIGURES_FILE).write_text(text + "\n", encoding="utf-8")

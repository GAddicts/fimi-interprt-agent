"""Read a run's message texts, and write its sample sets and figures."""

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
    loading.require_columns(part.path, [part.id_column, part.text_column])
    table = pq.read_table(part.path, columns=[part.id_column, part.text_column])
    return {
        str(message_id): "" if text is None else str(text)
        for message_id, text in zip(
            table.column(part.id_column).to_pylist(),
            table.column(part.text_column).to_pylist(),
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

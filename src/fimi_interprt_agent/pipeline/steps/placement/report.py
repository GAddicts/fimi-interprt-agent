"""Write a run's placements and summary."""

import json
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from attrs import asdict

from fimi_interprt_agent.pipeline.steps.placement import steps
from fimi_interprt_agent.pipeline.steps.placement.steps import Placement

_PLACEMENTS_FILE = "placements.parquet"
_SUMMARY_FILE = "summary.json"
_SCHEMA = pa.schema(
    [
        ("cluster_id", pa.string()),
        ("outcome", pa.string()),
        ("topic", pa.string()),
        ("subtopic", pa.string()),
        ("noise_category", pa.string()),
        ("confidence", pa.float64()),
        ("share", pa.float64()),
        ("answered_by", pa.string()),
        ("system_one_topic", pa.string()),
        ("lead", pa.float64()),
        ("on_topic_share", pa.float64()),
        ("drop_candidate", pa.bool_()),
        ("system_two_topic", pa.string()),
        ("messages", pa.int64()),
        ("system_one_calls", pa.int64()),
        ("system_two_calls", pa.int64()),
        ("input_tokens", pa.int64()),
        ("output_tokens", pa.int64()),
        ("system_two_input_tokens", pa.int64()),
        ("system_two_output_tokens", pa.int64()),
        ("elapsed_s", pa.float64()),
    ]
)


def write(placements: Sequence[Placement], run_dir: Path) -> steps.Summary:
    """Write placements.parquet and summary.json into `run_dir`; return the summary."""
    rows = [asdict(placement) for placement in placements]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=_SCHEMA), run_dir / _PLACEMENTS_FILE
    )
    summary = steps.summarise(placements)
    text = json.dumps(asdict(summary), ensure_ascii=False, indent=2)
    (run_dir / _SUMMARY_FILE).write_text(text + "\n", encoding="utf-8")
    return summary

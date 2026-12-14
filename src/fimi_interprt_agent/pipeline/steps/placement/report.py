"""Write a run's placements, its members' topics and its summary."""

import json
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from attrs import asdict

from fimi_interprt_agent.pipeline.steps.placement import steps
from fimi_interprt_agent.pipeline.steps.placement.steps import MessageTopic, Placement

_PLACEMENTS_FILE = "placements.parquet"
_MESSAGE_TOPICS_FILE = "message_topics.parquet"
_SUMMARY_FILE = "summary.json"
_PLACEMENTS_SCHEMA = pa.schema(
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
        ("on_topic_count", pa.int64()),
        ("system_two_topic", pa.string()),
        ("members_read", pa.int64()),
        ("families", pa.int64()),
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
_MESSAGE_TOPICS_SCHEMA = pa.schema(
    [
        ("cluster_id", pa.string()),
        ("message_id", pa.string()),
        ("representative_id", pa.string()),
        ("topic", pa.string()),
        ("on_topic", pa.bool_()),
        ("topic_probability", pa.float64()),
        ("other_probability", pa.float64()),
        ("status", pa.string()),
    ]
)


def write(
    placements: Sequence[Placement],
    messages: Sequence[MessageTopic],
    run_dir: Path,
    *,
    read_elapsed_s: float,
    unclustered: Sequence[MessageTopic] = (),
) -> steps.Summary:
    """Write placements, members' topics and summary into `run_dir`; return the summary.

    `read_elapsed_s` is the time System 1 took to read the members. `unclustered`
    holds the answers about messages in no cluster, written with a null cluster id
    after the members'.
    """
    rows = [asdict(placement) for placement in placements]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=_PLACEMENTS_SCHEMA),
        run_dir / _PLACEMENTS_FILE,
    )
    message_rows = [
        {
            "cluster_id": m.cluster_id,
            "message_id": m.message_id,
            "representative_id": m.representative_id,
            "topic": m.topic,
            "on_topic": m.on_topic,
            "topic_probability": m.topic_probability,
            "other_probability": m.other_probability,
            "status": m.status,
        }
        for m in (*messages, *unclustered)
    ]
    pq.write_table(
        pa.Table.from_pylist(message_rows, schema=_MESSAGE_TOPICS_SCHEMA),
        run_dir / _MESSAGE_TOPICS_FILE,
    )
    summary = steps.summarise(
        placements, messages, read_elapsed_s=read_elapsed_s, unclustered=unclustered
    )
    text = json.dumps(asdict(summary), ensure_ascii=False, indent=2)
    (run_dir / _SUMMARY_FILE).write_text(text + "\n", encoding="utf-8")
    return summary

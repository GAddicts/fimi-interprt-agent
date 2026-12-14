"""The report writes one row per member and the on-topic counts per cluster."""

import json

import pyarrow.parquet as pq

from fimi_interprt_agent.pipeline.steps.placement import report
from fimi_interprt_agent.pipeline.steps.placement.steps import MessageTopic, Placement


def test_report_writes_member_topics_and_counts_beside_placements(tmp_path):
    placement = Placement(
        cluster_id="c",
        outcome="other",
        topic=None,
        subtopic=None,
        noise_category=None,
        confidence=None,
        share=None,
        answered_by="system_one",
        system_one_topic="esc",
        lead=0.2,
        on_topic_share=0.5,
        on_topic_count=1,
        system_two_topic=None,
        members_read=2,
        families=2,
        messages=2,
        system_one_calls=2,
        system_two_calls=0,
        input_tokens=4,
        output_tokens=2,
        system_two_input_tokens=0,
        system_two_output_tokens=0,
        elapsed_s=0.0,
    )
    messages = [
        MessageTopic(
            "c",
            "m1",
            "m1",
            "answered",
            {"esc": 0.7, "other": 0.3},
            "esc",
            on_topic=True,
        ),
        MessageTopic("c", "m2", "m2", "failed", None, None, on_topic=False),
    ]

    report.write([placement], messages, tmp_path, read_elapsed_s=1.0)

    rows = pq.read_table(tmp_path / "message_topics.parquet").to_pylist()
    assert rows == [
        {
            "cluster_id": "c",
            "message_id": "m1",
            "representative_id": "m1",
            "topic": "esc",
            "on_topic": True,
            "topic_probability": 0.7,
            "other_probability": 0.3,
            "status": "answered",
        },
        {
            "cluster_id": "c",
            "message_id": "m2",
            "representative_id": "m2",
            "topic": None,
            "on_topic": False,
            "topic_probability": None,
            "other_probability": None,
            "status": "failed",
        },
    ]
    (row,) = pq.read_table(tmp_path / "placements.parquet").to_pylist()
    assert (row["on_topic_count"], row["members_read"], row["families"]) == (1, 2, 2)
    summary = json.loads((tmp_path / "summary.json").read_text("utf-8"))
    assert (summary["on_topic_share"], summary["decisions_per_s"]) == (1.0, 2.0)

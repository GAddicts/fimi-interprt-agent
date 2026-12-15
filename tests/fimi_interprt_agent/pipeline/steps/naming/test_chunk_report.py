"""Chunk naming's tables: message topics read, chunk tables and support written."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.steps.evidence import report as evidence_report
from fimi_interprt_agent.pipeline.steps.naming import chunk_report
from fimi_interprt_agent.pipeline.steps.naming.chunks import (
    ChunkCandidate,
    ChunkCluster,
    ChunkNarrative,
    ChunkRead,
    MergePair,
)
from fimi_interprt_agent.pipeline.steps.naming.steps import KindAnswer
from fimi_interprt_agent.pipeline.steps.sampling.passages import Passage
from fimi_interprt_agent.pipeline.steps.support.counting import Estimate, Totals
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Assignment,
    Confirmation,
    Judgement,
)


def test_a_message_has_its_topic_only_when_it_is_on_it(tmp_path):
    pq.write_table(
        pa.table(
            {
                "message_id": ["m1", "m2", "m3"],
                "topic": ["prices", "prices", None],
                "on_topic": [True, False, False],
            }
        ),
        tmp_path / "message_topics.parquet",
    )

    assert chunk_report.read_topics(tmp_path) == {
        "m1": "prices",
        "m2": None,
        "m3": None,
    }


def test_a_folder_without_message_topics_is_a_data_error(tmp_path):
    with pytest.raises(DataError, match="placements_dir"):
        chunk_report.read_topics(tmp_path)


def test_the_chunk_tables_hold_one_row_per_cluster_candidate_pair_and_read(tmp_path):
    chunk_report.write(
        [ChunkCluster("k1", 4, 2, 1.0, "prices", named=True)],
        [ChunkCandidate("k1-n1", "k1", "prices", "narratives", "A claim.")],
        group_of={"k1-n1": "k1-n1"},
        pairs=[MergePair("a", "b", 2, "member", 0.8, 0.7, 0.6, asked=True, same=True)],
        reads=[
            ChunkRead(
                "k1-n1",
                "c1",
                "m1",
                None,
                sampled=False,
                verdict="states",
                states=0.9,
                asked=True,
                confirmed=True,
            )
        ],
        run_dir=tmp_path,
    )

    clusters = pq.read_table(tmp_path / "chunk_clusters.parquet").to_pylist()
    candidates = pq.read_table(tmp_path / "chunk_candidates.parquet").to_pylist()
    pairs = pq.read_table(tmp_path / "chunk_merge_pairs.parquet").to_pylist()
    reads = pq.read_table(tmp_path / "chunk_assignments.parquet").to_pylist()
    assert clusters[0]["named"] and candidates[0]["narrative_id"] == "k1-n1"
    assert (pairs[0]["round"], pairs[0]["kind"], pairs[0]["states_ba"]) == (
        2,
        "member",
        0.6,
    )
    assert reads == [
        {
            "narrative_id": "k1-n1",
            "chunk_id": "c1",
            "parent_id": "m1",
            "rank": None,
            "sampled": False,
            "system_one": "states",
            "states": 0.9,
            "confirm_asked": True,
            "confirmed": True,
        }
    ]


def test_the_narratives_and_their_support_read_back_as_a_naming_runs(tmp_path):
    totals = Totals(
        yes_chunks=4,
        yes_parents=2,
        confirmed_chunks=2,
        confirmed_parents=1,
        chunks_exact=Estimate(3.0, 1.0, 4.0),
        parents_exact=Estimate.counted(1),
        tail_chunks=10,
        tail_answered=4,
        tail_yes=2,
        tail_confirm_answered=2,
        tail_confirmed=1,
        chunks_tail=Estimate(2.5, 0.5, 8.0),
        parents_tail=Estimate(2.5, 0.5, 8.0),
    )
    narrative = ChunkNarrative(
        id="k1-n1",
        sentence="A claim.",
        list="narratives",
        scope="prices",
        cluster_id="k1",
        cluster_ids=("k1", "k2"),
        topics=("prices",),
        candidates=2,
        merge_round=1,
        read_depth=250,
        kind=KindAnswer("framing", 0.9),
        judgement=Judgement("review", "low_support"),
        totals=totals,
        unclustered=0,
        disputing=0,
        clusters=1,
        sources=None,
        earliest=None,
    )
    supported = (
        [
            Assignment(
                "k1-n1", "m1", "answered", "states", 0.9, None, Passage(0, 4), 0, 0, 0
            )
        ],
        [Confirmation("k1-n1", "m1", "answered", "states", 0, 0)],
    )

    chunk_report.write_narratives(
        [narrative], supported, [], in_cluster={"m1": True}, run_dir=tmp_path
    )

    (row,) = pq.read_table(tmp_path / "narratives.parquet").to_pylist()
    assert (row["families"], row["parents_exact"], row["estimated"]) == (1, 1, True)
    assert (row["chunks_exact_low"], row["exact_estimated"]) == (1.0, True)
    assert (row["chunks_tail_low"], row["parents_total"]) == (0.5, 3.5)
    assert (row["cluster_ids"], row["read_depth"]) == (["k1", "k2"], 250)
    supporters = evidence_report.read_supporters(tmp_path, {"m1": "Text of m1."})
    assert [(s.representative_id, s.passage_end) for s in supporters["k1-n1"]] == [
        ("m1", 4)
    ]
    assert (tmp_path / "trace.jsonl").read_text("utf-8") == ""

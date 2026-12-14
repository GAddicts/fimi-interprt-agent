"""Naming report: prompts, phrases and placements load; results, checkpoints write."""

import json
from datetime import UTC, datetime

import pyarrow.parquet as pq
import pytest
from attrs import evolve

from nuikit.errors import ConfigError, DataError

from fimi_interprt_agent import paths
from fimi_interprt_agent.pipeline.steps.naming import report, steps
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    KindAnswer,
    Proposal,
    Scope,
    ScopeCluster,
    ScopeResult,
    StageDecisions,
    TraceRecord,
)
from fimi_interprt_agent.pipeline.steps.sampling.passages import Passage
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Assignment,
    Candidate,
    Confirmed,
    Figures,
    Judgement,
    Unit,
)


def test_project_prompt_reads_with_version_of_its_bytes():
    prompts = report.read_prompts(paths.PROMPTS_DIR)

    content = (paths.PROMPTS_DIR / "propose.md").read_bytes()
    assert prompts.propose.version == steps.version_of(content)
    assert prompts.propose.text == content.decode("utf-8")


@pytest.mark.parametrize(
    "sentence",
    [
        "According to the governor, the dam broke overnight",
        "The ministry claims that the dam broke overnight",
        "Bots flood the comments under every post",
    ],
)
def test_project_phrase_list_flags_each_forbidden_wording(sentence):
    phrases = report.read_prompts(paths.PROMPTS_DIR).attribution

    assert steps.attribution(sentence, phrases) is not None


def test_missing_prompt_raises_config_error_naming_its_path(tmp_path):
    with pytest.raises(ConfigError, match=r"propose\.md"):
        report.read_prompts(tmp_path)


def test_invalid_phrase_list_raises_config_error_naming_file_and_line(tmp_path):
    (tmp_path / "propose.md").write_text("prompt", encoding="utf-8")
    (tmp_path / "attribution_phrases.txt").write_text("re:(\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=r"attribution_phrases\.txt: line 1"):
        report.read_prompts(tmp_path)


def test_placements_keep_clusters_with_a_topic_and_their_on_topic_members(
    tmp_path, write_table
):
    write_table(
        tmp_path,
        "placements",
        {
            "cluster_id": ["a", "b", "c"],
            "outcome": ["placed", "noise_category", "unsure"],
            "topic": ["t1", None, "t2"],
        },
    )
    write_table(
        tmp_path,
        "message_topics",
        {
            "cluster_id": ["a", "a", None, None, None, None],
            "message_id": ["m1", "m2", "u1", "u2", "u3", "u4"],
            "representative_id": ["m1", "m2", "u1", "u1", "u3", "u4"],
            "topic": ["t1", "t1", "t1", "t1", "t2", "t2"],
            "on_topic": [True, False, True, True, True, False],
        },
    )

    found = report.read_placements(tmp_path)

    assert dict(found.topics) == {"a": "t1", "c": "t2"}
    assert found.on_topic == frozenset({"m1"})


def test_placements_group_on_topic_texts_in_no_cluster_by_topic_and_family(
    tmp_path, write_table
):
    write_table(
        tmp_path,
        "placements",
        {"cluster_id": ["a"], "outcome": ["placed"], "topic": ["t1"]},
    )
    write_table(
        tmp_path,
        "message_topics",
        {
            "cluster_id": [None, None, None, None],
            "message_id": ["u1", "u2", "u3", "u4"],
            "representative_id": ["u1", "u1", "u3", "u4"],
            "topic": ["t1", "t1", "t2", "t2"],
            "on_topic": [True, True, True, False],
        },
    )

    found = report.read_placements(tmp_path)

    assert dict(found.unclustered) == {
        "t1": (Unit("u1", ("u1", "u2")),),
        "t2": (Unit("u3", ("u3",)),),
    }


def test_a_folder_without_placements_is_refused(tmp_path):
    with pytest.raises(DataError, match="placements_dir"):
        report.read_placements(tmp_path)


def _result() -> ScopeResult:
    units = (Unit("r1", ("r1", "m1"), "a"), Unit("r2", ("r2",), "a"))
    scope = Scope("t", (ScopeCluster("a", units, (), members=4),))
    candidate = Candidate("a-r1-1", "Bread is dear.", "t", "a", 1)
    states = Assignment(
        "a-r1-1", "r1", "answered", "states", 0.9, 0.0, Passage(0, 3), 1, 1, 1
    )
    other = Assignment(
        "a-r1-1", "r2", "answered", "unrelated", 0.1, 0.0, Passage(0, 3), 1, 1, 1
    )
    trace = TraceRecord(
        "t", "a", 1, "p1", ("r1", "r2"), ("Bread is dear.",), "answered", "", 5, 2, 0.1
    )
    return ScopeResult(
        scope=scope,
        candidates=(candidate,),
        assignments=(states, other),
        judgements={"a-r1-1": Judgement("selected")},
        figures={"a-r1-1": Figures(1, 0, 2, 0, 1, None, None, 0.5)},
        proposals=(Proposal("a", 1, "proposed", ("a-r1-1",)),),
        trace=(trace,),
        assign_elapsed_s=2.0,
    )


def test_a_run_writes_its_tables_and_coverage_by_family_and_by_message(tmp_path):
    result = _result()
    clusters = [
        steps.cluster_figures("a", 4, result),
        steps.cluster_figures("z", 2, None),
    ]
    summary = steps.summarise([result], clusters, elapsed_s=3.0)

    report.write([result], clusters, summary, tmp_path)

    assert pq.read_schema(tmp_path / "narratives.parquet").names == [
        "id",
        "cluster_id",
        "scope",
        "round",
        "sentence",
        "kind",
        "kind_probability",
        "status",
        "reason",
        "covered_by",
        "families",
        "unclustered",
        "messages",
        "disputing",
        "clusters",
        "sources",
        "earliest",
        "share",
        "complete",
        "sampled",
    ]
    assert pq.read_table(tmp_path / "assignments.parquet").num_rows == 3
    rows = pq.read_table(tmp_path / "clusters.parquet").to_pylist()
    assert [(r["cluster_id"], r["scope"], r["covered_share"]) for r in rows] == [
        ("a", "t", 0.5),
        ("z", None, 0.0),
    ]
    written = json.loads((tmp_path / "summary.json").read_text("utf-8"))
    assert (written["family_coverage"], written["message_coverage"]) == (0.5, 2 / 6)
    assert written["candidates"]["selected"] == 1
    assert (written["decisions"], written["decisions_per_s"]) == (2, 1.0)
    trace = (tmp_path / "trace.jsonl").read_text("utf-8").splitlines()
    assert json.loads(trace[0])["message_ids"] == ["r1", "r2"]


def test_a_checkpoint_reads_back_the_result_and_fingerprint_it_stored(tmp_path):
    result = evolve(
        _result(),
        figures={
            "a-r1-1": Figures(1, 0, 2, 0, 1, 1, datetime(2026, 10, 1, tzinfo=UTC), 0.5)
        },
        kinds={"a-r1-1": KindAnswer("framing", 0.75)},
        decisions=StageDecisions(1, 2, 0, 0),
        incomplete=frozenset({"a-r1-1"}),
        sampled=frozenset({"a-r1-1"}),
    )
    clusters = [steps.cluster_figures("a", 4, result)]

    report.write_checkpoint(
        result, clusters, fingerprint={"scope": "t", "seed": 0}, run_dir=tmp_path
    )
    stored = report.read_fingerprints(tmp_path, ["t", "u"])
    found = report.read_checkpoint(tmp_path, "t")

    assert stored == {"t": {"scope": "t", "seed": 0}}
    assert found.result == result
    assert not list((tmp_path / "scopes").glob(".*"))


def test_a_sampled_pick_is_marked_apart_from_a_budget_incomplete_one(tmp_path):
    result = evolve(_result(), sampled=frozenset({"a-r1-1"}))
    clusters = [steps.cluster_figures("a", 4, result)]

    report.write(
        [result], clusters, steps.summarise([result], clusters, elapsed_s=1.0), tmp_path
    )

    row = pq.read_table(tmp_path / "narratives.parquet").to_pylist()[0]
    assert (row["sampled"], row["complete"]) == (True, True)
    written = json.loads((tmp_path / "summary.json").read_text("utf-8"))
    assert (written["sampled"], written["incomplete"]) == (1, 0)


def test_a_checkpoint_stored_before_sampling_reads_back_with_none_sampled(tmp_path):
    result = _result()
    clusters = [steps.cluster_figures("a", 4, result)]
    folder = report.write_checkpoint(
        result, clusters, fingerprint={"scope": "t"}, run_dir=tmp_path
    )
    stored = json.loads((folder / "result.json").read_text("utf-8"))
    del stored["sampled"]
    (folder / "result.json").write_text(json.dumps(stored), "utf-8")

    found = report.read_checkpoint(tmp_path, "t")

    assert found.result == result


def _judged_run(write_table, folder):
    write_table(
        folder,
        "narratives",
        {
            "id": ["s", "t", "r"],
            "sentence": ["S.", "T.", "R."],
            "kind": ["framing", "event", "framing"],
            "status": ["selected", "selected", "review"],
            "reason": [None, None, "low_gain"],
            "cluster_id": ["a", "a", "b"],
        },
    )
    write_table(
        folder,
        "clusters",
        {
            "cluster_id": ["a", "b"],
            "members": [4, 2],
            "families_read": [3, 2],
            "selected": [2, 0],
            "review": [0, 1],
        },
    )


def test_unconfirmed_narratives_go_to_review_and_those_not_asked_get_nulls(
    tmp_path, write_table
):
    _judged_run(write_table, tmp_path)

    report.write_confirmed(
        tmp_path,
        {"s": Confirmed(1, 2, 0.25), "t": Confirmed(3, 3, 1.0)},
        unconfirmed={"s"},
    )

    rows = pq.read_table(tmp_path / "narratives.parquet").to_pylist()
    assert [
        (r["status"], r["reason"], r["families_confirmed"], r["confirmed_share"])
        for r in rows
    ] == [
        ("review", "unconfirmed", 1, 0.25),
        ("selected", None, 3, 1.0),
        ("review", "low_gain", None, None),
    ]


def test_coverage_on_confirmed_support_is_added_and_statuses_counted_again(
    tmp_path, write_table
):
    _judged_run(write_table, tmp_path)
    report.write_confirmed(tmp_path, {"s": Confirmed(0, 0, 0.0)}, unconfirmed={"s"})

    totals = report.write_confirmed_cover(
        tmp_path,
        {"a": steps.ConfirmedCover(families=1, messages=2)},
        report.read_judged(tmp_path),
    )

    rows = pq.read_table(tmp_path / "clusters.parquet").to_pylist()
    assert [
        (r["selected"], r["review"], r["covered_share_confirmed"]) for r in rows
    ] == [(1, 1, 0.5), (0, 1, 0.0)]
    assert totals == (1, 5, 2, 6)

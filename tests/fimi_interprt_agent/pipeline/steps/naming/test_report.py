"""Naming report: prompts and phrases load, results write their checks."""

import json

import pyarrow.parquet as pq
import pytest
from attrs import evolve

from nuikit.errors import ConfigError

from fimi_interprt_agent import paths
from fimi_interprt_agent.pipeline.steps.naming import report, steps
from fimi_interprt_agent.pipeline.steps.naming.steps import ClusterResult, SentenceCheck

EMPTY = ClusterResult(
    cluster_id="c1",
    sampling_status="too_small",
    outcome="too_small",
    narrative=None,
    second_narrative=None,
    coverage=None,
    specificity=None,
    dispute_share=None,
    revisions=0,
    check=None,
    trace=(),
)


def test_project_prompts_read_with_version_of_their_bytes():
    prompts = report.read_prompts(paths.PROMPTS_DIR)

    content = (paths.PROMPTS_DIR / "revise.md").read_bytes()
    assert prompts.revise.version == steps.version_of(content)
    assert prompts.revise.text == content.decode("utf-8")


@pytest.mark.parametrize(
    "sentence",
    [
        "Pro-Russian channels hide the losses at Pokrovsk",
        "Kyiv shelled the market, as Russian military units claim",
        "According to the governor, the dam broke overnight",
        "The ministry claims that the dam broke overnight",
        "Russian media say the dam broke overnight",
        "Bots flood the comments under every post",
    ],
)
def test_project_phrase_list_flags_each_forbidden_wording(sentence):
    phrases = report.read_prompts(paths.PROMPTS_DIR).attribution

    assert steps.attribution(sentence, phrases) is not None


def test_project_phrase_list_leaves_plain_claim_and_social_media_alone():
    phrases = report.read_prompts(paths.PROMPTS_DIR).attribution

    for sentence in (
        "Ukraine lowers the conscription age to eighteen",
        "Social media users mock the mobilisation law",
    ):
        assert steps.attribution(sentence, phrases) is None


def test_missing_prompt_raises_config_error_naming_its_path(tmp_path):
    with pytest.raises(ConfigError, match=r"name\.md"):
        report.read_prompts(tmp_path)


def test_invalid_phrase_list_raises_config_error_naming_file_and_line(tmp_path):
    for name in ("name", "revise", "second_claim"):
        (tmp_path / f"{name}.md").write_text("prompt", encoding="utf-8")
    (tmp_path / "attribution_phrases.txt").write_text("re:(\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=r"attribution_phrases\.txt: line 1"):
        report.read_prompts(tmp_path)


def test_cluster_without_estimates_writes_nulls_and_counts_its_outcome(tmp_path):
    report.write([EMPTY], tmp_path)

    row = pq.read_table(tmp_path / "narratives.parquet").to_pylist()[0]
    assert (row["coverage"], row["coverage_count"], row["specificity"]) == (
        None,
        0,
        None,
    )
    assert (row["words"], row["length_ok"], row["attribution_flag"]) == (
        None,
        None,
        None,
    )
    summary = json.loads((tmp_path / "summary.json").read_text("utf-8"))
    assert (summary["clusters"]["too_small"], summary["model_calls"]) == (1, 0)
    assert (tmp_path / "trace.jsonl").read_text("utf-8") == ""


def test_sentence_checks_are_written_per_cluster_and_counted_in_summary(tmp_path):
    long = evolve(
        EMPTY,
        cluster_id="c1",
        narrative="x",
        check=SentenceCheck(words=20, length_ok=False, attribution_pattern=None),
    )
    flagged = evolve(
        EMPTY,
        cluster_id="c2",
        narrative="y",
        check=SentenceCheck(words=8, length_ok=True, attribution_pattern="bots"),
    )

    report.write([long, flagged, EMPTY], tmp_path)

    rows = pq.read_table(tmp_path / "narratives.parquet").to_pylist()
    assert [
        (r["words"], r["length_ok"], r["attribution_flag"], r["attribution_pattern"])
        for r in rows[:2]
    ] == [(20, False, False, None), (8, True, True, "bots")]
    summary = json.loads((tmp_path / "summary.json").read_text("utf-8"))
    assert (
        summary["length_failed"],
        summary["attribution_flagged"],
        summary["median_words"],
    ) == (1, 1, 14)

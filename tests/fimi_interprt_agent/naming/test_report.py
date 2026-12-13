"""Naming report: prompts carry their version; results without estimates write nulls."""

import json

import pyarrow.parquet as pq
import pytest

from nuikit.errors import ConfigError

from fimi_interprt_agent import paths
from fimi_interprt_agent.naming import report, steps
from fimi_interprt_agent.naming.steps import ClusterResult


def test_project_prompts_read_with_version_of_their_bytes():
    prompts = report.read_prompts(paths.PROMPTS_DIR)

    content = (paths.PROMPTS_DIR / "revise.md").read_bytes()
    assert prompts.revise.version == steps.version_of(content)
    assert prompts.revise.text == content.decode("utf-8")


def test_missing_prompt_raises_config_error_naming_its_path(tmp_path):
    with pytest.raises(ConfigError, match=r"name\.md"):
        report.read_prompts(tmp_path)


def test_cluster_without_estimates_writes_nulls_and_counts_its_outcome(tmp_path):
    result = ClusterResult(
        cluster_id="c1",
        sampling_status="too_small",
        outcome="too_small",
        narrative=None,
        second_narrative=None,
        coverage=None,
        specificity=None,
        dispute_share=None,
        revisions=0,
        trace=(),
    )

    report.write([result], tmp_path)

    row = pq.read_table(tmp_path / "narratives.parquet").to_pylist()[0]
    assert (row["coverage"], row["coverage_count"], row["specificity"]) == (
        None,
        0,
        None,
    )
    summary = json.loads((tmp_path / "summary.json").read_text("utf-8"))
    assert (summary["clusters"]["too_small"], summary["model_calls"]) == (1, 0)
    assert (tmp_path / "trace.jsonl").read_text("utf-8") == ""

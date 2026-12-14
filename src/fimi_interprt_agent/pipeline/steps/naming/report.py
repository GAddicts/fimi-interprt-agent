"""Read the step prompts, and write a run's narratives, trace and summary."""

import json
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from attrs import asdict

from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.steps.naming import steps
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    ClusterResult,
    Prompt,
    Prompts,
)

_NARRATIVES_FILE = "narratives.parquet"
_TRACE_FILE = "trace.jsonl"
_SUMMARY_FILE = "summary.json"
_PHRASES_FILE = "attribution_phrases.txt"
_SCHEMA = pa.schema(
    [
        ("cluster_id", pa.string()),
        ("sampling_status", pa.string()),
        ("outcome", pa.string()),
        ("narrative", pa.string()),
        ("second_narrative", pa.string()),
        ("coverage", pa.float64()),
        ("coverage_low", pa.float64()),
        ("coverage_high", pa.float64()),
        ("coverage_count", pa.int64()),
        ("specificity", pa.float64()),
        ("specificity_count", pa.int64()),
        ("dispute_share", pa.float64()),
        ("revisions", pa.int64()),
        ("words", pa.int64()),
        ("length_ok", pa.bool_()),
        ("attribution_flag", pa.bool_()),
        ("attribution_pattern", pa.string()),
        ("model_calls", pa.int64()),
        ("input_tokens", pa.int64()),
        ("output_tokens", pa.int64()),
    ]
)


def read_prompts(folder: Path) -> Prompts:
    """Return the prompts and the attribution phrases in `folder`.

    The prompts are `name.md`, `revise.md` and `second_claim.md`, the phrases
    `attribution_phrases.txt`.
    """
    return Prompts(
        name=_read_prompt(folder, "name"),
        revise=_read_prompt(folder, "revise"),
        second_claim=_read_prompt(folder, "second_claim"),
        attribution=_read_phrases(folder / _PHRASES_FILE),
    )


def _read_phrases(path: Path) -> tuple[steps.Phrase, ...]:
    if not path.is_file():
        raise ConfigError(f"no phrase list {path}; restore it from git")
    try:
        return steps.parse_phrases(path.read_text(encoding="utf-8"))
    except ValueError as err:
        raise ConfigError(f"{path}: {err}; fix that line") from err


def _read_prompt(folder: Path, name: str) -> Prompt:
    path = folder / f"{name}.md"
    if not path.is_file():
        raise ConfigError(f"no prompt {path}; restore it from git")
    content = path.read_bytes()
    return Prompt(
        name=name, text=content.decode("utf-8"), version=steps.version_of(content)
    )


def write(results: Sequence[ClusterResult], run_dir: Path) -> steps.Summary:
    """Write narratives.parquet, trace.jsonl and summary.json; return the summary."""
    rows = [_row(result) for result in results]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=_SCHEMA), run_dir / _NARRATIVES_FILE
    )
    with (run_dir / _TRACE_FILE).open("w", encoding="utf-8") as trace:
        for result in results:
            for record in result.trace:
                trace.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    summary = steps.summarise(results)
    text = json.dumps(asdict(summary), ensure_ascii=False, indent=2)
    (run_dir / _SUMMARY_FILE).write_text(text + "\n", encoding="utf-8")
    return summary


def _row(result: ClusterResult) -> dict[str, object]:
    coverage, specificity, check = result.coverage, result.specificity, result.check
    pattern = check and check.attribution_pattern
    return {
        "cluster_id": result.cluster_id,
        "sampling_status": result.sampling_status,
        "outcome": result.outcome,
        "narrative": result.narrative,
        "second_narrative": result.second_narrative,
        "coverage": coverage and coverage.share,
        "coverage_low": coverage and coverage.low,
        "coverage_high": coverage and coverage.high,
        "coverage_count": coverage.count if coverage else 0,
        "specificity": specificity and specificity.share,
        "specificity_count": specificity.count if specificity else 0,
        "dispute_share": result.dispute_share,
        "revisions": result.revisions,
        "words": check and check.words,
        "length_ok": check and check.length_ok,
        "attribution_flag": check and pattern is not None,
        "attribution_pattern": pattern,
        "model_calls": result.model_calls,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
    }

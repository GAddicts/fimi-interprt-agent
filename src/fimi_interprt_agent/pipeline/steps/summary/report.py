"""Read the summary prompt; write narratives with summaries, the trace and figures."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from attrs import AttrsInstance, asdict

from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.steps.evidence.steps import Evidence
from fimi_interprt_agent.pipeline.steps.naming import steps as naming_steps
from fimi_interprt_agent.pipeline.steps.naming.steps import Prompt
from fimi_interprt_agent.pipeline.steps.summary.steps import (
    SummaryResult,
    TraceRecord,
)

TRACE_FILE = "trace.jsonl"
_SUMMARY_FILE = "summary.json"
_PROMPT_NAME = "summarise"
_ADDED = pa.schema(
    [
        ("evidence_status", pa.string()),
        ("quotes", pa.int64()),
        ("single_text_sources", pa.int64()),
        ("summary", pa.string()),
        ("summary_status", pa.string()),
        ("summary_checks_failed", pa.string()),
        ("summary_calls", pa.int64()),
    ]
)


def read_prompt(folder: Path) -> Prompt:
    """Return the summary's system prompt, `summarise.md` in `folder`.

    Raises:
        ConfigError: The file is missing.
    """
    path = folder / f"{_PROMPT_NAME}.md"
    if not path.is_file():
        raise ConfigError(f"no prompt {path}; restore it from git")
    content = path.read_bytes()
    return Prompt(
        name=_PROMPT_NAME,
        text=content.decode("utf-8"),
        version=naming_steps.version_of(content),
    )


def write_narratives(
    evidence: Sequence[Evidence],
    results: Sequence[SummaryResult],
    *,
    source: Path,
    dest: Path,
) -> None:
    """Write the narratives of `source` with their evidence and summary columns.

    Columns of the same names in `source` are replaced; a narrative without
    evidence or summary gets nulls there.
    """
    table = pq.read_table(source)
    table = table.drop_columns([n for n in _ADDED.names if n in table.column_names])
    by_evidence = {e.narrative_id: e for e in evidence}
    by_summary = {r.narrative_id: r for r in results}
    ids = [str(i) for i in table.column("id").to_pylist()]
    values: dict[str, list[object]] = {name: [] for name in _ADDED.names}
    for narrative_id in ids:
        e = by_evidence.get(narrative_id)
        r = by_summary.get(narrative_id)
        values["evidence_status"].append(None if e is None else e.status)
        values["quotes"].append(None if e is None else e.reported)
        values["single_text_sources"].append(None if e is None else e.sources)
        values["summary"].append(None if r is None else r.text)
        values["summary_status"].append(None if r is None else r.status)
        values["summary_checks_failed"].append(
            None if r is None else ",".join(r.checks_failed)
        )
        values["summary_calls"].append(None if r is None else r.calls)
    for field in _ADDED:
        table = table.append_column(
            field, pa.array(values[field.name], type=field.type)
        )
    pq.write_table(table, dest)


def copy_trace(source: Path, dest: Path) -> None:
    """Copy a run's trace without its summary records; no file: start an empty one."""
    lines = []
    if source.is_file():
        lines = [
            line + "\n"
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line).get("step") != "summary"
        ]
    dest.write_text("".join(lines), encoding="utf-8")


def append_trace(records: Sequence[TraceRecord], path: Path) -> None:
    """Append the summary's writer calls to a trace."""
    with path.open("a", encoding="utf-8") as trace:
        for record in records:
            trace.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def stage_figures(figures: AttrsInstance, *, elapsed_s: float) -> dict[str, Any]:
    """Return a stage's figures with its wall time, as JSON."""
    return {**asdict(figures), "wall_s": elapsed_s}


def write_run_summary(stages: Mapping[str, Mapping[str, Any]], run_dir: Path) -> None:
    """Write the figures of every stage as summary.json in `run_dir`."""
    text = json.dumps(stages, ensure_ascii=False, indent=2, default=str)
    (run_dir / _SUMMARY_FILE).write_text(text + "\n", encoding="utf-8")

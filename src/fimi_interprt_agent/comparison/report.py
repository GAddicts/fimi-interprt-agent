"""Ask a decider every item, and write and read a run's verdicts and agreement."""

import json
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from attrs import asdict

from nuikit.errors import DataError

from fimi_interprt_agent.comparison import verdicts
from fimi_interprt_agent.comparison.agreement import Comparison, Summary
from fimi_interprt_agent.comparison.questions import Item
from fimi_interprt_agent.comparison.verdicts import Verdict
from fimi_interprt_agent.decisions.base import (
    Decider,
    DecisionFailed,
    DecisionRefused,
)

_VERDICTS_FILE = "verdicts.parquet"
_AGREEMENT_FILE = "agreement.json"


def ask(
    decider: Decider[Any], items: Sequence[Item], *, concurrency: int
) -> list[Verdict]:
    """Ask `decider` every item on `concurrency` threads; verdicts keep item order."""

    def one(item: Item) -> Verdict:
        start = time.perf_counter()
        try:
            decision = decider.decide(item.state, item.question)
        except DecisionRefused as err:
            elapsed_s = time.perf_counter() - start
            return verdicts.unanswered(
                item, status="refused", detail=err.category, elapsed_s=elapsed_s
            )
        except DecisionFailed as err:
            elapsed_s = time.perf_counter() - start
            return verdicts.unanswered(
                item, status="failed", detail=err.reason, elapsed_s=elapsed_s
            )
        return verdicts.answered(item, decision, elapsed_s=time.perf_counter() - start)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one, items))


def write(
    results: Sequence[Verdict],
    *,
    summary: Summary,
    comparisons: Mapping[str, Comparison],
    run_dir: Path,
) -> None:
    """Write verdicts.parquet and agreement.json into `run_dir`."""
    rows = [
        {**asdict(verdict), "probabilities": json.dumps(dict(verdict.probabilities))}
        for verdict in results
    ]
    schema = pa.schema(
        [
            ("item_id", pa.string()),
            ("cluster_id", pa.string()),
            ("message_id", pa.string()),
            ("origin", pa.string()),
            ("status", pa.string()),
            ("answer", pa.string()),
            ("confidence", pa.float64()),
            ("probabilities", pa.string()),
            ("input_tokens", pa.int64()),
            ("output_tokens", pa.int64()),
            ("elapsed_s", pa.float64()),
            ("detail", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), run_dir / _VERDICTS_FILE)
    agreement = {
        "summary": asdict(summary),
        "against": {name: asdict(c) for name, c in comparisons.items()},
    }
    text = json.dumps(agreement, ensure_ascii=False, indent=2)
    (run_dir / _AGREEMENT_FILE).write_text(text + "\n", encoding="utf-8")


def read(run_dir: Path) -> list[Verdict]:
    """Return the verdicts an earlier run wrote into `run_dir`."""
    path = run_dir / _VERDICTS_FILE
    if not path.is_file():
        raise DataError(
            f"no {_VERDICTS_FILE} in {run_dir}; name in `against` a run of "
            "fimi-interprt-agent-compare-readers that finished"
        )
    return [
        Verdict(**{**row, "probabilities": json.loads(row["probabilities"])})
        for row in pq.read_table(path).to_pylist()
    ]

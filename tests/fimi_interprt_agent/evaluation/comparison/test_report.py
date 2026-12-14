"""Asking records refusals and failures per item in order; verdicts round-trip."""

import json

import pyarrow.parquet as pq
import pytest
from attrs import define

from nuikit.errors import DataError

from fimi_interprt_agent.evaluation.comparison import agreement, report
from fimi_interprt_agent.evaluation.comparison.questions import Item
from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    Decision,
    DecisionFailed,
    DecisionRefused,
    Question,
)
from fimi_interprt_agent.pipeline.models.decisions.questions import states_question


@define
class ScriptedDecider(Decider[DeciderConfig]):
    """Decider that refuses texts saying "refuse", fails on "fail", else says states."""

    def decide(self, state: str, question: Question) -> Decision:
        if state == "refuse":
            raise DecisionRefused("bio")
        if state == "fail":
            raise DecisionFailed("timeout")
        probabilities = {"states": 1.0, "disputes": 0.0, "unrelated": 0.0}
        return Decision(
            "states",
            probabilities,
            1.0,
            input_tokens=5,
            output_tokens=1,
            decided_by="scripted",
        )


def _item(n: int, state: str) -> Item:
    return Item(
        id=f"c:m{n}",
        cluster_id="c",
        message_id=f"m{n}",
        origin="member",
        state=state,
        question=states_question("n"),
    )


ITEMS = [_item(0, "fine"), _item(1, "refuse"), _item(2, "fail"), _item(3, "fine")]


def _ask():
    decider = ScriptedDecider(DeciderConfig(kind="scripted"))
    return report.ask(decider, ITEMS, concurrency=3)


def test_ask_keeps_item_order_and_records_each_outcome():
    verdicts = _ask()

    assert [v.item_id for v in verdicts] == [item.id for item in ITEMS]
    assert [(v.status, v.answer, v.detail) for v in verdicts] == [
        ("answered", "states", ""),
        ("refused", "", "bio"),
        ("failed", "", "timeout"),
        ("answered", "states", ""),
    ]


def test_written_verdicts_read_back_equal(tmp_path):
    verdicts = _ask()
    summary = agreement.summarize(verdicts)

    report.write(
        verdicts,
        summary=summary,
        comparisons={"old": agreement.compare(verdicts, verdicts)},
        run_dir=tmp_path,
    )

    assert report.read(tmp_path) == verdicts
    written = json.loads((tmp_path / "agreement.json").read_text(encoding="utf-8"))
    assert (written["summary"]["refused"], written["against"]["old"]["shared"]) == (
        1,
        2,
    )


def test_reading_run_without_verdicts_raises_data_error(tmp_path):
    with pytest.raises(DataError, match=r"no verdicts\.parquet"):
        report.read(tmp_path)


def test_verdicts_record_the_kind_that_answered():
    verdicts = _ask()

    assert [v.decided_by for v in verdicts] == ["scripted", "", "", "scripted"]


def test_verdicts_written_before_the_kind_was_recorded_read_with_it_empty(tmp_path):
    verdicts = _ask()
    report.write(
        verdicts,
        summary=agreement.summarize(verdicts),
        comparisons={},
        run_dir=tmp_path,
    )
    path = tmp_path / "verdicts.parquet"
    pq.write_table(pq.read_table(path).drop_columns(["decided_by"]), path)

    assert {v.decided_by for v in report.read(tmp_path)} == {""}

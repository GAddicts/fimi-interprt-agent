"""`trace-posts` traces an interpreter run's narratives to posts, in process."""

import json
from datetime import UTC, datetime

import pyarrow.parquet as pq
import pytest
from attrs import define, field
from hydra import compose, initialize_config_dir

from fimi_interprt_agent import paths
from fimi_interprt_agent.cli import trace_posts
from fimi_interprt_agent.pipeline.models.stores.base import (
    LinkingPost,
    NearPost,
    Store,
    StoreConfig,
    VectorModel,
)

AT = datetime(2026, 10, 3, tzinfo=UTC)


@define
class FakeStore(Store[StoreConfig]):
    """Store whose posts are fixed; records what it was asked."""

    checked: bool = field(default=False)
    closed: bool = field(default=False)
    asked: list = field(factory=list)

    def check(self):
        self.checked = True
        return VectorModel("bge-m3", "hashed", 8)

    def nearest(self, vector, *, k, platforms_exclude):
        self.asked.append(("nearest", k, list(platforms_exclude)))
        return [
            NearPost("p3", 0.9, "x.com", AT),
            NearPost("p3", 0.8, "x.com", AT),
            NearPost("p4", 0.7, "telegram", AT),
        ]

    def permalinks(self, message_ids):
        known = {"a1": "https://www.site.fr/x/?utm_source=t", "a3": "http://site.fr/y"}
        return {m: known[m] for m in message_ids if m in known}

    def linking(self, keys, *, platforms_exclude):
        self.asked.append(("linking", sorted(keys), list(platforms_exclude)))
        return [
            LinkingPost("p1", "https://site.fr/x#c", "x.com", AT),
            LinkingPost("p2", "https://site.fr/x?id=2", "x.com", AT),
        ]

    def texts(self, message_ids):
        return {m: f"post {m}" for m in message_ids}

    def close(self):
        self.closed = True


def _interpreter_run(folder, write_table):
    folder.mkdir()
    write_table(
        folder,
        "narratives",
        {
            "id": ["n1", "n2", "n3"],
            "sentence": ["A.", "B.", "C."],
            "status": ["selected", "selected", "review"],
        },
    )
    write_table(
        folder,
        "assignments",
        {
            "narrative_id": ["n1", "n1", "n2", "n3"],
            "message_id": ["a1", "a2", "a3", "a1"],
            "verdict": ["states", "unrelated", "states", "states"],
        },
    )


def _run(tmp_path, monkeypatch, write_table, store, *overrides):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    _interpreter_run(tmp_path / "interpret", write_table)
    if store is not None:
        monkeypatch.setattr(trace_posts.StoreFactory, "from_config", lambda _: store)
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(
            config_name="trace_posts",
            overrides=[
                f"run_dir={tmp_path / 'interpret'}",
                "embedder=hashed",
                "~embedder.model",
                "~embedder.revision",
                "run_name=trial",
                *overrides,
            ],
        )
    trace_posts.main(cfg)
    return tmp_path / "runs" / "trial"


def test_selected_narratives_are_traced_by_link_and_by_nearest_posts(
    tmp_path, monkeypatch, write_table, capsys
):
    store = FakeStore(StoreConfig(kind="fake"))

    run_dir = _run(tmp_path, monkeypatch, write_table, store, "trace.k=5")

    rows = pq.read_table(run_dir / "post_traces.parquet").to_pylist()
    assert [
        (r["narrative_id"], r["message_id"], r["route"], r["article_id"], r["verdict"])
        for r in rows
    ] == [
        ("n1", "p1", "link", "a1", None),
        ("n1", "p3", "semantic", None, "states"),
        ("n1", "p4", "semantic", None, "states"),
        ("n2", "p3", "semantic", None, "states"),
        ("n2", "p4", "semantic", None, "states"),
    ]
    assert rows[1]["similarity"] == 0.9 and rows[1]["states"] == 1.0
    assert rows[0]["posted_at"] == AT
    assert store.asked[0] == ("linking", ["site.fr/x", "site.fr/y"], ["news"])
    assert store.asked[1] == ("nearest", 5, ["news"])
    assert store.closed
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert (summary["narratives"], summary["articles"]) == (2, 2)
    assert summary["link"]["posts"] == 1
    assert summary["semantic_states"]["platforms"] == {"x.com": 1, "telegram": 1}
    assert summary["decisions"] == 4
    assert "2 posts near a narrative, 2 of them state" in capsys.readouterr().out


def test_a_trace_above_max_decisions_is_refused_before_the_store_is_asked(
    tmp_path, monkeypatch, write_table
):
    store = FakeStore(StoreConfig(kind="fake"))

    with pytest.raises(SystemExit) as exit_info:
        _run(
            tmp_path,
            monkeypatch,
            write_table,
            store,
            "trace.k=300",
            "support.max_decisions=599",
        )

    assert exit_info.value.code == 2
    assert not store.checked
    assert not (tmp_path / "runs").exists()


def test_a_store_without_its_dsn_is_refused_before_any_run(
    tmp_path, monkeypatch, write_table, capsys
):
    monkeypatch.delenv("TRACE_TEST_DSN", raising=False)

    with pytest.raises(SystemExit) as exit_info:
        _run(
            tmp_path,
            monkeypatch,
            write_table,
            None,
            "store.dsn_env=TRACE_TEST_DSN",
        )

    assert exit_info.value.code == 2
    assert "TRACE_TEST_DSN" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()

"""The pgvector store sends queries its HNSW index serves and keeps the run's ids."""

from datetime import UTC, datetime

import numpy as np
import psycopg
import pytest
from attrs import define, field

from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.models.stores.base import StoreFailed, VectorModel
from fimi_interprt_agent.pipeline.models.stores.items import pgvector

AT = datetime(2026, 10, 3, tzinfo=UTC)
_MODEL = {"SELECT hf_name": [("BAAI/bge-m3", 1024, "cosine")]}


@define
class FakeConnection:
    """Records each statement and answers it from `replies`, by its first words."""

    replies: dict
    error: Exception | None = None
    sent: list = field(factory=list)
    rows: list = field(factory=list)
    closed: bool = False

    def execute(self, query, params=None):
        self.sent.append((query, params))
        if self.error is not None:
            raise self.error
        for start, rows in self.replies.items():
            if query.startswith(start):
                self.rows = rows
                return self
        self.rows = []
        return self

    def fetchall(self):
        return self.rows

    def close(self):
        self.closed = True


def _store(monkeypatch, connection, **config):
    monkeypatch.setenv("TEST_DSN", "postgresql://agent@db/fimi")
    store = pgvector.PgvectorStore(
        pgvector.PgvectorStoreConfig(kind="pgvector", dsn_env="TEST_DSN", **config)
    )
    store._connect = lambda dsn, *, timeout_s: connection
    return store


def test_the_knn_query_orders_by_the_index_cast_with_filters_inside():
    query = pgvector.nearest_sql(cast="halfvec", dims=1024)

    inner = query[query.index("FROM (") : query.index(") t")]
    assert (
        "ORDER BY embedding::halfvec(1024) <=> %(q)s::halfvec(1024) LIMIT %(k)s"
        in inner
    )
    assert (
        "WHERE model_id = %(model)s AND platform <> ALL(%(exclude)s)" in inner,
        query.endswith("ORDER BY distance"),
    ) == (True, True)


def test_the_link_query_cuts_each_url_to_its_key():
    query = pgvector.linking_sql()

    assert (
        "regexp_replace(lower(u.url), '^[a-z][a-z0-9+.-]*://', '')" in query,
        query.endswith("= ANY(%(keys)s)"),
    ) == (True, True)


def test_check_reads_the_model_and_sets_the_index_search(monkeypatch):
    connection = FakeConnection(_MODEL)
    store = _store(monkeypatch, connection, ef_search=500)

    model = store.check()

    assert model == VectorModel("bge-m3", "BAAI/bge-m3", 1024)
    assert [params for _, params in connection.sent] == [
        {"model": "bge-m3"},
        {"ef": "500", "scan": "relaxed_order"},
    ]


def test_configured_dims_win_over_the_models_table(monkeypatch):
    store = _store(monkeypatch, FakeConnection(_MODEL), dims=512)

    assert store.check().dims == 512


def test_check_without_the_dsn_in_the_environment_names_the_variable(monkeypatch):
    store = _store(monkeypatch, FakeConnection(_MODEL))
    monkeypatch.delenv("TEST_DSN")

    with pytest.raises(ConfigError, match="TEST_DSN"):
        store.check()


@pytest.mark.parametrize(
    ("replies", "reason"),
    [
        ({}, "no model bge-m3"),
        ({"SELECT hf_name": [("BAAI/bge-m3", 1024, "l2")]}, "compared by l2"),
    ],
)
def test_a_model_the_trace_cannot_use_is_refused(monkeypatch, replies, reason):
    with pytest.raises(ConfigError, match=reason):
        _store(monkeypatch, FakeConnection(replies)).check()


def test_a_connection_that_fails_is_a_config_error(monkeypatch):
    store = _store(monkeypatch, None)

    def refuse(dsn, *, timeout_s):
        raise psycopg.OperationalError("refused")

    store._connect = refuse

    with pytest.raises(ConfigError, match="cannot connect"):
        store.check()


def test_nearest_sends_the_vector_and_maps_rows_in_order(monkeypatch):
    connection = FakeConnection(
        {
            **_MODEL,
            "SELECT message_id, platform": [
                ("p1", "x.com", AT, 0.91),
                ("p2", "tiktok", None, 0.8),
            ],
        }
    )
    store = _store(monkeypatch, connection)

    posts = store.nearest(
        np.array([0.5, 0.25], dtype=np.float32), k=2, platforms_exclude=["news"]
    )

    assert [(p.message_id, p.platform, p.posted_at, p.similarity) for p in posts] == [
        ("p1", "x.com", AT, 0.91),
        ("p2", "tiktok", None, 0.8),
    ]
    assert connection.sent[-1][1] == {
        "q": "[0.5,0.25]",
        "model": "bge-m3",
        "exclude": ["news"],
        "k": 2,
    }


def test_links_come_back_with_their_post_for_the_keys_asked(monkeypatch):
    connection = FakeConnection(
        {**_MODEL, "SELECT u.message_id": [("p1", "https://site.fr/x", "x.com", AT)]}
    )
    store = _store(monkeypatch, connection)

    links = store.linking({"site.fr/x"}, platforms_exclude=[])

    assert [(lp.message_id, lp.url, lp.platform) for lp in links] == [
        ("p1", "https://site.fr/x", "x.com")
    ]
    assert connection.sent[-1][1] == {"keys": ["site.fr/x"], "exclude": []}


def test_permalinks_of_run_ids_are_asked_by_store_ids_and_keep_run_ids(
    monkeypatch,
):
    connection = FakeConnection(
        {**_MODEL, "SELECT message_id, permalink": [("news:a1", "https://site.fr/x")]}
    )

    permalinks = _store(monkeypatch, connection).permalinks(["a1", "news:a2"])

    assert (permalinks, connection.sent[-1][1]) == (
        {"a1": "https://site.fr/x"},
        {"ids": ["news:a1", "news:a2"]},
    )


def test_a_null_text_becomes_empty(monkeypatch):
    connection = FakeConnection(
        {**_MODEL, "SELECT message_id, text": [("p1", "words"), ("p2", None)]}
    )

    texts = _store(monkeypatch, connection).texts(["p1", "p2"])

    assert texts == {"p1": "words", "p2": ""}


def test_a_failing_query_is_a_store_failure(monkeypatch):
    connection = FakeConnection(_MODEL)
    store = _store(monkeypatch, connection)
    store.check()
    connection.error = psycopg.errors.QueryCanceled("timeout")

    with pytest.raises(StoreFailed, match="QueryCanceled"):
        store.texts(["p1"])


def test_close_closes_the_connection(monkeypatch):
    connection = FakeConnection(_MODEL)
    store = _store(monkeypatch, connection)
    store.check()

    store.close()

    assert connection.closed

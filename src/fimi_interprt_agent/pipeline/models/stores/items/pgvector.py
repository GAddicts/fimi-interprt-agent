"""`pgvector` store: PostgreSQL with pgvector, the team's `core` and `vec` schemas.

Messages are `core.messages`, their links `core.message_urls`, their vectors
`vec.embeddings`, one HNSW index per model on a cast of `embedding` and the models
`vec.models`. Statements are never prepared, so Postgres plans each query with its
values and matches the model's partial index.
"""

from collections.abc import Callable, Collection, Sequence
from typing import TYPE_CHECKING, Any, Literal, override

import numpy as np
from attrs import define, field
from numpy.typing import NDArray
from pydantic import Field, PositiveInt

from nuikit.errors import ConfigError

from fimi_interprt_agent import paths

if TYPE_CHECKING:
    import psycopg
from fimi_interprt_agent.pipeline.models.stores.base import (
    HOST_PREFIX_PATTERN,
    QUERY_PATTERN,
    SCHEME_PATTERN,
    TRAILING_SLASH_PATTERN,
    LinkingPost,
    NearPost,
    Store,
    StoreConfig,
    StoreFactory,
    StoreFailed,
    VectorModel,
)

type Cast = Literal["halfvec", "vector"]

_MODEL_SQL = "SELECT hf_name, dims, distance FROM vec.models WHERE model_id = %(model)s"
_MODEL_IDS_SQL = "SELECT model_id FROM vec.models ORDER BY model_id"
_SETTINGS_SQL = (
    "SELECT set_config('hnsw.ef_search', %(ef)s, false), "
    "set_config('hnsw.iterative_scan', %(scan)s, false)"
)
_PERMALINKS_SQL = (
    "SELECT message_id, permalink FROM core.messages "
    "WHERE message_id = ANY(%(ids)s) AND permalink IS NOT NULL"
)
_TEXTS_SQL = (
    "SELECT message_id, text FROM core.messages WHERE message_id = ANY(%(ids)s)"
)


class PgvectorStoreConfig(StoreConfig):
    """Settings of the `pgvector` store."""

    dsn_env: str = Field(
        default="FIMI_DB_DSN",
        description="name of the environment variable that holds the connection "
        "string, never the string itself",
    )
    model_id: str = Field(
        default="bge-m3",
        description="row of vec.models; embedder.model must be its hf_name",
    )
    cast: Cast = Field(
        default="halfvec",
        description="halfvec|vector, as the model's HNSW index casts `embedding`; "
        "another reads every row",
    )
    dims: PositiveInt | None = Field(
        default=None, description="dimension of the cast; null: vec.models.dims"
    )
    ef_search: PositiveInt = Field(
        default=400,
        description="hnsw.ef_search: candidates the index keeps per query; with "
        "iterative_scan off, fewer than trace.k rows come back when it is smaller",
    )
    iterative_scan: Literal["off", "relaxed_order", "strict_order"] = Field(
        default="relaxed_order",
        description="hnsw.iterative_scan: off|relaxed_order|strict_order; off: "
        "excluded platforms can leave fewer than trace.k rows",
    )
    connect_timeout_s: PositiveInt = 10
    article_id_prefix: str = Field(
        default="news:",
        description="added to each run article id lacking it, to find it in "
        "core.messages; post_traces.parquet keeps the run's ids",
    )


def nearest_sql(*, cast: Cast, dims: int) -> str:
    """Return the k-NN query on `vec.embeddings`, cast as the model's index.

    Its filters stay inside the subquery that orders by distance, on columns of
    `vec.embeddings`, so the HNSW index serves it.
    """
    vector = f"{cast}({dims})"
    distance = f"embedding::{vector} <=> %(q)s::{vector}"
    return (
        "SELECT message_id, platform, posted_at, 1 - distance AS similarity FROM ("
        f"SELECT message_id, platform, posted_at, {distance} AS distance "
        "FROM vec.embeddings "
        "WHERE model_id = %(model)s AND platform <> ALL(%(exclude)s) "
        f"ORDER BY {distance} LIMIT %(k)s) t "
        "ORDER BY distance"
    )


def linking_sql() -> str:
    """Return the query of the links whose key is one of `%(keys)s`.

    The key is `base.link_key` written in SQL, with its patterns.
    """
    key = "lower(u.url)"
    for pattern in (
        SCHEME_PATTERN,
        HOST_PREFIX_PATTERN,
        QUERY_PATTERN,
        TRAILING_SLASH_PATTERN,
    ):
        key = f"regexp_replace({key}, '{pattern}', '')"
    return (
        "SELECT u.message_id, u.url, m.platform, u.posted_at "
        "FROM core.message_urls u JOIN core.messages m USING (message_id) "
        f"WHERE m.platform <> ALL(%(exclude)s) AND {key} = ANY(%(keys)s)"
    )


def _vector_literal(vector: NDArray[np.float32]) -> str:
    """Return `vector` in pgvector's text format."""
    return "[" + ",".join(f"{float(x):.7g}" for x in vector) + "]"


def _near_posts(rows: Sequence[tuple[Any, ...]]) -> list[NearPost]:
    """Return the rows of `nearest_sql` as near posts, in order."""
    return [NearPost(str(m), float(s), str(p), t) for m, p, t, s in rows]


def _linking_posts(rows: Sequence[tuple[Any, ...]]) -> list[LinkingPost]:
    """Return the rows of `linking_sql` as linking posts, in order."""
    return [LinkingPost(str(m), str(u), str(p), t) for m, u, p, t in rows]


def _open(dsn: str, *, timeout_s: int) -> psycopg.Connection[Any]:
    import psycopg

    return psycopg.connect(
        dsn, autocommit=True, prepare_threshold=None, connect_timeout=timeout_s
    )


@StoreFactory.register("pgvector")  # Outermost: attrs replaces the class.
@define
class PgvectorStore(Store[PgvectorStoreConfig]):
    """Store that queries PostgreSQL over one connection, opened by `check`."""

    # Any: a test hands in a fake connection with the same `execute` and `close`.
    _connect: Callable[..., Any] = field(init=False, default=_open)
    _connection: Any = field(init=False, default=None)
    _model: VectorModel | None = field(init=False, default=None)

    @override
    def check(self) -> VectorModel:
        import psycopg

        if self._model is not None:
            return self._model
        name = self.config.dsn_env
        dsn = paths.environment_value(name)
        if dsn is None:
            raise ConfigError(
                f"the environment variable {name} holds no connection string; put "
                f"{name}=postgresql://USER:PASSWORD@HOST:PORT/DB in .env, or name "
                "another variable with store.dsn_env"
            )
        try:
            self._connection = self._connect(
                dsn, timeout_s=self.config.connect_timeout_s
            )
        except psycopg.Error as err:
            raise ConfigError(
                f"cannot connect to the database {name} names: "
                f"{type(err).__name__}; check {name}, the server and the tunnel"
            ) from err
        self._model = self._read_model()
        self._rows(
            _SETTINGS_SQL,
            {"ef": str(self.config.ef_search), "scan": self.config.iterative_scan},
        )
        return self._model

    def _read_model(self) -> VectorModel:
        model_id = self.config.model_id
        rows = self._rows(_MODEL_SQL, {"model": model_id})
        if not rows:
            known = ", ".join(str(r[0]) for r in self._rows(_MODEL_IDS_SQL, {}))
            raise ConfigError(
                f"vec.models has no model {model_id}; registered: "
                f"{known or 'none'}; set store.model_id to one of them"
            )
        hf_name, dims, distance = rows[0]
        if distance != "cosine":
            raise ConfigError(
                f"the vectors of {model_id} are compared by {distance}, the trace "
                "reads cosine similarity; set store.model_id to a model whose "
                "distance is cosine"
            )
        return VectorModel(model_id, str(hf_name), self.config.dims or int(dims))

    @override
    def nearest(
        self,
        vector: NDArray[np.float32],
        *,
        k: int,
        platforms_exclude: Collection[str],
    ) -> list[NearPost]:
        model = self.check()
        query = nearest_sql(cast=self.config.cast, dims=model.dims)
        params = {
            "q": _vector_literal(vector),
            "model": model.model_id,
            "exclude": list(platforms_exclude),
            "k": k,
        }
        return _near_posts(self._rows(query, params))

    @override
    def permalinks(self, message_ids: Sequence[str]) -> dict[str, str]:
        self.check()
        run_ids = {self._store_id(m): m for m in message_ids}
        rows = self._rows(_PERMALINKS_SQL, {"ids": list(run_ids)})
        return {run_ids[str(m)]: str(p) for m, p in rows if str(m) in run_ids}

    def _store_id(self, article_id: str) -> str:
        prefix = self.config.article_id_prefix
        return article_id if article_id.startswith(prefix) else prefix + article_id

    @override
    def linking(
        self, keys: Collection[str], *, platforms_exclude: Collection[str]
    ) -> list[LinkingPost]:
        self.check()
        params = {"keys": list(keys), "exclude": list(platforms_exclude)}
        return _linking_posts(self._rows(linking_sql(), params))

    @override
    def texts(self, message_ids: Sequence[str]) -> dict[str, str]:
        self.check()
        rows = self._rows(_TEXTS_SQL, {"ids": list(message_ids)})
        return {str(m): "" if t is None else str(t) for m, t in rows}

    @override
    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
            self._model = None

    def _rows(self, query: str, params: dict[str, Any]) -> list[tuple[Any, ...]]:
        import psycopg

        try:
            return list(self._connection.execute(query, params).fetchall())
        except psycopg.Error as err:
            raise StoreFailed(f"{type(err).__name__}: {err}") from err

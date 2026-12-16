"""Measure the HNSW k-NN query of `trace-posts` against an exact scan in pgvector.

Samples `--queries` vectors of `--model-id` from `vec.embeddings` (seed 3), finds the
`--k` nearest messages of each by an exact scan (index scans off, parallel workers
on), then with the HNSW index at each `--ef` value of `hnsw.ef_search`
(`hnsw.iterative_scan=relaxed_order`). The query is the `pgvector` store's own, with
the platforms of `--platforms-exclude` left out. For each `ef_search` it reports
the mean overlap with the exact top k (recall) and the median latency; the exact
scan's median latency too. Prints the figures as JSON and writes them to `--output`
when given. Message ids and texts are never printed.

The connection string is read from the environment variable `--dsn-env` names
(`FIMI_DB_DSN` by default, loaded from `.env`); the login only reads. An exact scan
of a million vectors takes seconds per query, so keep `--queries` small. Run it with
`env -u VIRTUAL_ENV uv run scripts/hnsw_bench.py [--model-id bge-m3] [--cast halfvec]
[--dims 1024] [--k 100] [--ef 40,100,200,400,800] [--queries 30] [--output PATH]`; a
relative path is taken from the repository root.
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any, LiteralString, cast

import psycopg
import rootutils

from fimi_interprt_agent import paths
from fimi_interprt_agent.pipeline.models.stores.items import pgvector

# Loads .env, which holds the connection string.
rootutils.setup_root(__file__, indicator=".project-root")

type _Connection = psycopg.Connection[tuple[Any, ...]]

_SAMPLE_SQL = (
    "SELECT embedding::text FROM vec.embeddings TABLESAMPLE SYSTEM (%(percent)s) "
    "WHERE model_id = %(model)s AND platform <> ALL(%(exclude)s)"
)


def main() -> None:
    args = _parse()
    dsn = paths.environment_value(args.dsn_env)
    if dsn is None:
        raise SystemExit(
            f"the environment variable {args.dsn_env} is empty; put "
            f"{args.dsn_env}=postgresql://... in .env or name another with --dsn-env"
        )
    exclude = args.platforms_exclude.split(",") if args.platforms_exclude else []
    # The store builds it from a Literal cast and an int, so no value is spliced in.
    query = cast("LiteralString", pgvector.nearest_sql(cast=args.cast, dims=args.dims))
    conn: _Connection = psycopg.connect(dsn, autocommit=True, prepare_threshold=None)
    with conn:
        conn.execute("SET statement_timeout = 0")
        vectors = _sample(
            conn, model_id=args.model_id, exclude=exclude, count=args.queries
        )

        def nearest(vector: str) -> tuple[set[str], float]:
            params = {"q": vector, "model": args.model_id, "exclude": exclude}
            start_s = time.perf_counter()
            rows = conn.execute(query, params | {"k": args.k}).fetchall()
            return {r[0] for r in rows}, time.perf_counter() - start_s

        conn.execute("SET enable_indexscan = off")
        conn.execute("SET max_parallel_workers_per_gather = 8")
        exact = [nearest(v) for v in vectors]
        conn.execute("SET enable_indexscan = on")
        conn.execute("SET hnsw.iterative_scan = relaxed_order")
        figures: dict[str, Any] = {
            "model_id": args.model_id,
            "queries": len(vectors),
            "k": args.k,
            "exact_median_ms": statistics.median(s for _, s in exact) * 1000,
            "ef": [],
        }
        for ef in (int(x) for x in args.ef.split(",")):
            conn.execute("SELECT set_config('hnsw.ef_search', %s, false)", (str(ef),))
            found = [nearest(v) for v in vectors]
            figures["ef"].append(
                {
                    "ef_search": ef,
                    "recall": statistics.mean(
                        len(got & want) / max(len(want), 1)
                        for (got, _), (want, _) in zip(found, exact, strict=True)
                    ),
                    "median_ms": statistics.median(s for _, s in found) * 1000,
                }
            )
    text = json.dumps(figures, indent=2)
    print(text)
    if args.output is not None:
        (paths.ROOT / args.output).write_text(text + "\n", encoding="utf-8")


def _sample(
    conn: _Connection, *, model_id: str, exclude: list[str], count: int
) -> list[str]:
    """Return `count` stored vectors of `model_id` in pgvector's text format."""
    params = {"percent": 0.1, "model": model_id, "exclude": exclude}
    vectors = [r[0] for r in conn.execute(_SAMPLE_SQL, params).fetchall()]
    if len(vectors) < count:
        raise SystemExit(f"only {len(vectors)} vectors sampled; lower --queries")
    random.Random(3).shuffle(vectors)
    return vectors[:count]


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn-env", default="FIMI_DB_DSN")
    parser.add_argument("--model-id", default="bge-m3")
    parser.add_argument("--cast", choices=["halfvec", "vector"], default="halfvec")
    parser.add_argument("--dims", type=int, default=1024)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--ef", default="40,100,200,400,800")
    parser.add_argument("--queries", type=int, default=30)
    parser.add_argument("--platforms-exclude", default="news")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main()

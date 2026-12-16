"""Time UMAP and HDBSCAN on the CPU (umap-learn, hdbscan) against the GPU (cuML).

Reads an n by d array of float vectors from a `.npy` file (memory-mapped) and, for
each size of `--sizes`, draws that many rows (seed 0) and clusters them on the GPU
and, for the sizes of `--cpu-sizes`, on the CPU too. The settings are topikit's
chunk run: UMAP to 100 dimensions, cosine, 10 neighbours, min_dist 0.1, then
HDBSCAN with min_cluster_size 4 and min_samples 2. A CPU run that outlasts
`--budget-s` is stopped and reported with `censored_after_s`, with its UMAP time if
UMAP finished. Prints one JSON line per backend and size (seconds of UMAP and of
HDBSCAN, clusters, noise share) and appends it to `--output` when given.

The script declares its CPU dependencies (PEP 723), which the project does not
install; cuML and CuPy are imported only for the GPU runs, so a GPU machine needs
them installed (RAPIDS, matching its CUDA), and `--skip-gpu` leaves them out. Run
it with `uv run scripts/cluster_bench.py EMBEDDINGS.npy --sizes 100000,400000
[--cpu-sizes 100000] [--budget-s 1500] [--skip-gpu] [--output PATH]`.
"""

# /// script
# requires-python = ">=3.12"  # The cuML 26.12 wheels it ran with are built for 3.12.
# dependencies = ["numpy", "umap-learn", "hdbscan"]
# ///

import argparse
import json
import multiprocessing as mp
import time
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any

import numpy as np


def _sample(path: Path, n: int) -> np.ndarray:
    """Return `n` rows of the array at `path`, drawn with seed 0, as float32."""
    vectors = np.load(path, mmap_mode="r")
    size = min(n, vectors.shape[0])
    rows = np.random.default_rng(0).choice(vectors.shape[0], size=size, replace=False)
    return np.asarray(vectors[np.sort(rows)], dtype=np.float32)


def _run_gpu(path: Path, n: int) -> dict[str, Any]:
    """Return the GPU times and clusters of `n` rows."""
    import cupy as cp
    from cuml.cluster import HDBSCAN
    from cuml.manifold import UMAP

    x = _sample(path, n)
    start_s = time.perf_counter()
    y = UMAP(
        n_components=100,
        n_neighbors=10,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
        build_algo="nn_descent",
    ).fit_transform(x)
    cp.cuda.runtime.deviceSynchronize()
    umap_s = time.perf_counter() - start_s
    start_s = time.perf_counter()
    labels = HDBSCAN(min_cluster_size=4, min_samples=2).fit(y).labels_
    labels = cp.asnumpy(labels) if hasattr(labels, "get") else np.asarray(labels)
    return {
        "backend": "gpu",
        "n": n,
        "umap_s": umap_s,
        "hdbscan_s": time.perf_counter() - start_s,
        **_clusters(labels),
    }


def _cpu(path: Path, n: int, queue: Queue[dict[str, Any]]) -> None:
    import hdbscan
    import umap

    x = _sample(path, n)
    start_s = time.perf_counter()
    y = umap.UMAP(
        n_components=100,
        n_neighbors=10,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
        low_memory=True,
    ).fit_transform(x)
    figures: dict[str, Any] = {
        "backend": "cpu",
        "n": n,
        "umap_s": time.perf_counter() - start_s,
    }
    queue.put(figures)
    start_s = time.perf_counter()
    labels = (
        hdbscan.HDBSCAN(min_cluster_size=4, min_samples=2, core_dist_n_jobs=-1)
        .fit(y)
        .labels_
    )
    queue.put(
        figures
        | {"hdbscan_s": time.perf_counter() - start_s, **_clusters(np.asarray(labels))}
    )


def _run_cpu(path: Path, n: int, *, budget_s: float) -> dict[str, Any]:
    """Return the CPU times and clusters of `n` rows, stopped after `budget_s`."""
    queue: Queue[dict[str, Any]] = mp.Queue()
    process = mp.Process(target=_cpu, args=(path, n, queue))
    process.start()
    process.join(budget_s)
    last: dict[str, Any] = {"backend": "cpu", "n": n}
    while not queue.empty():
        last = queue.get()
    if process.is_alive():
        process.terminate()
        last |= {"censored_after_s": budget_s}
    return last


def _clusters(labels: np.ndarray) -> dict[str, Any]:
    return {"clusters": int(labels.max() + 1), "noise": float((labels < 0).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", type=Path, help="an n by d .npy array")
    parser.add_argument("--sizes", required=True, help="comma-separated row counts")
    parser.add_argument("--cpu-sizes", default="", help="sizes also run on the CPU")
    parser.add_argument("--budget-s", type=float, default=1500)
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    cpu_sizes = {int(x) for x in args.cpu_sizes.split(",") if x}
    for n in (int(x) for x in args.sizes.split(",")):
        runs = [] if args.skip_gpu else [_run_gpu(args.embeddings, n)]
        if n in cpu_sizes:
            runs.append(_run_cpu(args.embeddings, n, budget_s=args.budget_s))
        for figures in runs:
            line = json.dumps(figures)
            print(line, flush=True)
            if args.output is not None:
                with args.output.open("a", encoding="utf-8") as out:
                    out.write(line + "\n")


if __name__ == "__main__":
    main()

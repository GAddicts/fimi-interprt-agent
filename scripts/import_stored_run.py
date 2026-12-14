"""Write one stored run of the old pipeline as a manifest, embedding its messages.

The agent never embeds in production: the clustering tool supplies the embeddings.
An old run has none, so this script loads its five parquet tables, embeds the chosen
text of every message with a sentence-transformers model and writes into the output
folder:

- `messages.parquet`, `clusters.parquet` and `embeddings.npz`, as the manifest names;
- `manifest.json`, naming the embedding model and its revision.

A message whose chosen text is blank is left out. The files are written into
`<output_dir>.part` and then moved into place one by one, so rerunning the script
replaces the output whole.

The script declares its own dependencies (PEP 723), which the project does not
install. Run it with
`env -u VIRTUAL_ENV uv run --with-editable . scripts/import_stored_run.py STORED_RUN_DIR
OUTPUT_DIR [--text original|translated] [--model MODEL] [--revision SHA]
[--batch-size N] [--device cuda|mps|cpu]`; relative paths are taken from the
repository root. The model downloads on the first run.
"""

# /// script
# requires-python = ">=3.14"
# dependencies = ["sentence-transformers", "torch"]
# ///

import argparse
import re
import shutil
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fimi_interprt_agent.evaluation.stored_runs import exporting, loading, selection
from fimi_interprt_agent.paths import ROOT

DEFAULT_MODEL = "jinaai/jina-embeddings-v5-text-nano-clustering"
DEFAULT_REVISION = "1f2f45acee2315af5aba78cf0d09e920727978e0"
DEFAULT_BATCH_SIZE = 32
REVISION_PATTERN = re.compile(r"[0-9a-f]{40}")
OUTPUT_FILES = (
    "messages.parquet",
    "clusters.parquet",
    "embeddings.npz",
    "manifest.json",
)


def main() -> None:
    """Parse the arguments, embed the stored run and write the manifest."""
    args = _parse_args()
    stored_run_dir = _from_root(args.stored_run_dir)
    output_dir = _from_root(args.output_dir)

    exported = selection.export(loading.load(stored_run_dir), text=args.text)
    if not exported.message_ids:
        raise SystemExit(
            f"no message in {stored_run_dir} has a {args.text} text; "
            "choose the other --text or another stored run"
        )
    start = time.perf_counter()
    vectors = _embed(
        list(exported.texts), args.model, args.revision, args.batch_size, args.device
    )
    elapsed_s = time.perf_counter() - start

    staging = output_dir.with_name(f"{output_dir.name}.part")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    exporting.write(
        exported, vectors, staging, model=args.model, revision=args.revision
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_FILES:
        (staging / name).replace(output_dir / name)
    staging.rmdir()

    print(
        f"{len(exported.message_ids)} messages written, {exported.left_out} left out "
        f"for an empty {args.text} text; {len(exported.clusters)} clusters; "
        f"embedded in {elapsed_s:.1f} s with {args.model}"
    )
    print(f"manifest in {output_dir / 'manifest.json'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stored_run_dir", type=Path, help="five parquet tables")
    parser.add_argument("output_dir", type=Path, help="folder the manifest goes to")
    parser.add_argument(
        "--text", choices=["original", "translated"], default="original"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", type=_revision, default=DEFAULT_REVISION)
    parser.add_argument("--batch-size", type=_positive, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--device", help="default: cuda if available, else mps, else cpu"
    )
    return parser.parse_args()


def _revision(value: str) -> str:
    """Return `value` if it is a full commit sha, else refuse it."""
    if not REVISION_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a commit sha of 40 hex characters"
        )
    return value


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{value!r} is not a positive integer")
    return number


def _from_root(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _embed(
    texts: list[str], model: str, revision: str, batch_size: int, device: str | None
) -> NDArray[np.float32]:
    """Return one float32 vector per text, in order."""
    import torch
    from sentence_transformers import SentenceTransformer

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    encoder = SentenceTransformer(model, revision=revision, device=device)
    vectors = encoder.encode(texts, batch_size=batch_size)
    return np.asarray(vectors, dtype=np.float32)


if __name__ == "__main__":
    main()

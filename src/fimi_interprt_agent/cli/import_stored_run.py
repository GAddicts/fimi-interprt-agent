"""`fimi-interprt-agent-import-stored-run`: write a stored run as a manifest.

Usage:

    fimi-interprt-agent-import-stored-run stored_run_dir=PATH run_name=stored_run
    fimi-interprt-agent-import-stored-run stored_run_dir=PATH
        embedder=sentence_transformers embedder.device=mps    # one line

Writes runs/RUN_NAME/ with the resolved config, its provenance, messages.parquet,
clusters.parquet, embeddings.npz and manifest.json.
"""

import time

import click
import hydra
import rootutils
import structlog
from omegaconf import DictConfig

from nuikit import runs, seeding
from nuikit.errors import DataError, cli_boundary
from nuikit.logging import configure_logging

from fimi_interprt_agent import paths
from fimi_interprt_agent.config import ImportStoredRunConfig
from fimi_interprt_agent.embedders.base import EmbedderFactory
from fimi_interprt_agent.stored_runs import exporting, loading, selection

# Loads .env and sets PROJECT_ROOT for ${oc.env:...} in configs.
rootutils.setup_root(__file__, indicator=".project-root")

log = structlog.stdlib.get_logger()


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="import_stored_run")
@cli_boundary
def main(dict_cfg: DictConfig) -> None:
    cfg = ImportStoredRunConfig.from_hydra(dict_cfg)
    configure_logging(level=cfg.log_level, fmt=cfg.log_format)
    seeding.seed_everything(cfg.seed, deterministic=cfg.deterministic)
    stored = loading.load(cfg.stored_run_dir)
    exported = selection.export(stored, text=cfg.text)
    if not exported.message_ids:
        raise DataError(
            f"no message in {cfg.stored_run_dir} has a {cfg.text} text; "
            "set text to the other choice or point stored_run_dir at another run"
        )
    embedder = EmbedderFactory.from_config(cfg.embedder)
    embedder.embed(exported.texts[:1])  # Loads the model before the run starts.

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    start = time.perf_counter()
    vectors = embedder.embed(exported.texts)
    elapsed_s = time.perf_counter() - start
    manifest_path = exporting.write(
        exported,
        vectors,
        run_dir,
        model=embedder.model,
        revision=embedder.revision,
    )
    log.info(
        "import_stored_run_finished",
        run_dir=str(run_dir),
        messages=len(exported.message_ids),
        left_out=exported.left_out,
        clusters=len(exported.clusters),
        embedder=embedder.kind,
        embed_s=round(elapsed_s, 1),
    )

    click.echo(
        f"{len(exported.message_ids)} messages written, {exported.left_out} left out "
        f"for an empty {cfg.text} text; {len(exported.clusters)} clusters; "
        f"embedded in {elapsed_s:.1f} s with {embedder.model}"
    )
    click.echo(f"manifest in {manifest_path}")

"""`fimi-interprt-agent-sample`: draw the sets of every cluster of a manifest.

Usage:

    fimi-interprt-agent-sample    # runs/stored_run/manifest.json
    fimi-interprt-agent-sample manifest=PATH run_name=sets sampling.diversity=0.3

Writes runs/RUN_NAME/ with the resolved config, its provenance, samples.parquet
and sampling.json.
"""

import click
import hydra
import rootutils
import structlog
from omegaconf import DictConfig

from nuikit import runs, seeding
from nuikit.errors import DataError, cli_boundary
from nuikit.logging import configure_logging

from fimi_interprt_agent import paths
from fimi_interprt_agent.config import SampleConfig
from fimi_interprt_agent.pipeline.inputs.index import loading as index_loading
from fimi_interprt_agent.pipeline.inputs.manifests import loading as manifest_loading
from fimi_interprt_agent.pipeline.steps.sampling import figures, report, sets

# Loads .env and sets PROJECT_ROOT for ${oc.env:...} in configs.
rootutils.setup_root(__file__, indicator=".project-root")

log = structlog.stdlib.get_logger()


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="sample")
@cli_boundary
def main(dict_cfg: DictConfig) -> None:
    cfg = SampleConfig.from_hydra(dict_cfg)
    configure_logging(level=cfg.log_level, fmt=cfg.log_format)
    seeding.seed_everything(cfg.seed, deterministic=cfg.deterministic)
    manifest = manifest_loading.read(cfg.manifest, root=cfg.root or paths.ROOT)
    index = index_loading.load(manifest)
    texts = report.read_texts(manifest)
    if not index.cluster_codes:
        raise DataError(
            f"no message of {cfg.manifest} belongs to a cluster; "
            "point manifest at a run whose messages table has cluster ids"
        )

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    samples = [
        sets.draw(
            index,
            texts,
            cluster_id,
            settings=cfg.sampling,
            rng=sets.cluster_rng(cfg.seed, cluster_id),
        )
        for cluster_id in sorted(index.cluster_codes)
    ]
    found = figures.summarise(index, samples)
    report.write(samples, found, run_dir)
    log.info(
        "sample_finished",
        run_dir=str(run_dir),
        clusters=len(samples),
        families=found.families,
        members=found.members,
    )

    statuses = ", ".join(f"{n} {status}" for status, n in found.clusters.items())
    click.echo(f"{len(samples)} clusters: {statuses}")
    click.echo(f"{found.families} families among {found.members} members")
    for name, size in found.set_sizes.items():
        click.echo(f"{name}: {size.min} to {size.max}, median {size.median:g}")
    click.echo(f"results in {run_dir}")

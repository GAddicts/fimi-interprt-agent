"""`fimi-interprt-agent-place-clusters`: place each cluster in a taxonomy or drop it.

Usage:

    fimi-interprt-agent-place-clusters    # runs/stored_run/manifest.json, free kinds
    fimi-interprt-agent-place-clusters manifest=PATH taxonomy=PATH
        decider@system_one=systemone system_one.model=MODEL
        decider@system_two=haiku run_name=trial    # one line

Writes runs/RUN_NAME/ with the resolved config, its provenance, placements.parquet
and summary.json.
"""

import logging
import time
from typing import Any

import click
import hydra
import rootutils
import structlog
from omegaconf import DictConfig

from nuikit import runs, seeding
from nuikit.errors import ConfigError, DataError, cli_boundary
from nuikit.logging import configure_logging

from fimi_interprt_agent import paths
from fimi_interprt_agent.config import PlaceClustersConfig
from fimi_interprt_agent.pipeline.inputs.index import loading as index_loading
from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.manifests import loading as manifest_loading
from fimi_interprt_agent.pipeline.inputs.taxonomies import loading as taxonomy_loading
from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderFactory,
    DecisionFailed,
    DecisionRefused,
    Question,
)
from fimi_interprt_agent.pipeline.steps.placement import loop, report, steps
from fimi_interprt_agent.pipeline.steps.sampling import report as sampling_report
from fimi_interprt_agent.pipeline.steps.sampling import sets

# Loads .env and sets PROJECT_ROOT for ${oc.env:...} in configs.
rootutils.setup_root(__file__, indicator=".project-root")

log = structlog.stdlib.get_logger()


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="place_clusters")
@cli_boundary
def main(dict_cfg: DictConfig) -> None:
    cfg = PlaceClustersConfig.from_hydra(dict_cfg)
    configure_logging(level=cfg.log_level, fmt=cfg.log_format)
    # The HTTP clients log every request; nuikit has no hook for third-party loggers.
    if cfg.log_level != "debug":
        for name in ("httpx", "httpx2"):
            logging.getLogger(name).setLevel(logging.WARNING)
    seeding.seed_everything(cfg.seed, deterministic=cfg.deterministic)
    taxonomy = taxonomy_loading.load(cfg.taxonomy)
    manifest = manifest_loading.read(cfg.manifest, root=cfg.root or paths.ROOT)
    index = index_loading.load(manifest)
    texts = sampling_report.read_texts(manifest)
    cluster_ids = sorted(index.cluster_codes)[: cfg.limit_clusters]
    if not cluster_ids:
        raise DataError(
            f"no message of {cfg.manifest} belongs to a cluster; "
            "point manifest at a run whose messages table has cluster ids"
        )
    count = cfg.placement.messages_per_cluster
    read: dict[str, list[str]] = {}
    for cid in cluster_ids:
        sample = sets.draw(
            index,
            texts,
            cid,
            settings=cfg.sampling,
            rng=sets.cluster_rng(cfg.seed, cid),
        )
        # A cluster too small for a reading set is read from its first members.
        ids = sample.reading or search.members(index, cid)
        read[cid] = [texts[message_id] for message_id in ids[:count]]
    system_one = DeciderFactory.from_config(cfg.system_one)
    system_two = DeciderFactory.from_config(cfg.system_two)
    question = steps.topic_question(taxonomy)
    first_text = read[cluster_ids[0]][0]
    for key, decider in (("system_one", system_one), ("system_two", system_two)):
        _check_decider(decider, key=key, text=first_text, question=question)

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    start_s = time.perf_counter()
    placements = []
    for cid in cluster_ids:
        placement = loop.place_cluster(
            cid,
            read[cid],
            taxonomy=taxonomy,
            system_one=system_one,
            system_two=system_two,
            settings=cfg.placement,
            concurrency=cfg.concurrency,
        )
        log.info(
            "cluster_placed",
            cluster_id=cid,
            outcome=placement.outcome,
            answered_by=placement.answered_by,
        )
        placements.append(placement)
    summary = report.write(placements, run_dir)
    elapsed_s = time.perf_counter() - start_s
    log.info(
        "place_clusters_finished",
        run_dir=str(run_dir),
        system_one=system_one.kind,
        system_two=system_two.kind,
        clusters=len(placements),
        system_two_calls=summary.system_two_calls,
        elapsed_s=round(elapsed_s, 1),
    )

    outcomes = ", ".join(f"{n} {o}" for o, n in summary.clusters.items() if n)
    click.echo(f"{len(placements)} clusters: {outcomes}")
    alone = summary.system_one_only_share
    click.echo(
        "decided by System 1 alone: "
        + ("undefined" if alone is None else f"{alone:.0%}")
        + f"; drop candidates: {summary.drop_candidates}"
    )
    click.echo(
        f"{summary.system_one_calls} System 1 and {summary.system_two_calls} System 2 "
        f"calls, {summary.input_tokens} input and {summary.output_tokens} output "
        f"tokens, {elapsed_s:.0f} s"
    )
    click.echo(f"results in {run_dir}")


def _check_decider(
    decider: Decider[Any], *, key: str, text: str, question: Question
) -> None:
    """Raise a user error unless `decider` answers one first question."""
    try:
        decider.decide(text, question)
    except DecisionFailed as err:
        raise ConfigError(
            f"the {key} decider gave no answer to a first question: {err.reason}; "
            f"check the {key} settings, its server or credentials"
        ) from err
    except DecisionRefused:
        pass  # A refusal of one question says nothing about the others.

"""`fimi-interprt-agent-name-clusters`: propose narratives, assign texts, select a set.

Usage:

    fimi-interprt-agent-name-clusters    # runs/stored_run/manifest.json, free kinds
    fimi-interprt-agent-name-clusters manifest=PATH placements_dir=PATH writer=haiku
        decider=systemone decider.model=MODEL run_name=trial    # one line

Writes runs/RUN_NAME/ with the resolved config, its provenance, narratives.parquet,
assignments.parquet, clusters.parquet, trace.jsonl and summary.json.
"""

import logging
import time
from pathlib import Path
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
from fimi_interprt_agent.config import NameClustersConfig
from fimi_interprt_agent.pipeline.inputs.index import loading as index_loading
from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.manifests import loading as manifest_loading
from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderFactory,
    DecisionFailed,
    DecisionRefused,
)
from fimi_interprt_agent.pipeline.models.decisions.questions import states_question
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    Writer,
    WriteRefused,
    WriterFactory,
)
from fimi_interprt_agent.pipeline.steps.naming import loop, report, steps
from fimi_interprt_agent.pipeline.steps.naming.steps import Scope, ScopeCluster
from fimi_interprt_agent.pipeline.steps.sampling import families, sets
from fimi_interprt_agent.pipeline.steps.sampling import report as sampling_report
from fimi_interprt_agent.pipeline.steps.support import steps as support_steps

# Loads .env and sets PROJECT_ROOT for ${oc.env:...} in configs.
rootutils.setup_root(__file__, indicator=".project-root")

log = structlog.stdlib.get_logger()


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="name_clusters")
@cli_boundary
def main(dict_cfg: DictConfig) -> None:
    cfg = NameClustersConfig.from_hydra(dict_cfg)
    configure_logging(level=cfg.log_level, fmt=cfg.log_format)
    # The HTTP clients log every request; nuikit has no hook for third-party loggers.
    if cfg.log_level != "debug":
        for name in ("httpx", "httpx2"):
            logging.getLogger(name).setLevel(logging.WARNING)
    seeding.seed_everything(cfg.seed, deterministic=cfg.deterministic)
    manifest = manifest_loading.read(cfg.manifest, root=cfg.root or paths.ROOT)
    index = index_loading.load(manifest)
    texts = sampling_report.read_texts(manifest)
    info = report.read_info(manifest)
    placements = (
        None
        if cfg.placements_dir is None
        else report.read_placements(cfg.placements_dir)
    )
    cluster_ids = sorted(index.cluster_codes)[: cfg.limit_clusters]
    if not cluster_ids:
        raise DataError(
            f"no message of {cfg.manifest} belongs to a cluster; "
            "point manifest at a run whose messages table has cluster ids"
        )
    prompts = report.read_prompts(paths.PROMPTS_DIR)

    generators = {cid: sets.cluster_rng(cfg.seed, cid) for cid in cluster_ids}
    by_scope: dict[str, list[ScopeCluster]] = {}
    for cid in cluster_ids:
        scope_id = steps.scope_of(cid, placements)
        if scope_id is None:
            continue
        drawn = sets.draw(index, texts, cid, settings=cfg.sampling, rng=generators[cid])
        found = families.group(
            index, texts, cid, duplicate_similarity=cfg.sampling.duplicate_similarity
        )
        units = steps.units_in_scope(
            cid,
            found,
            placements=placements,
            max_members=cfg.support.max_members_read,
            rng=generators[cid],
        )
        by_scope.setdefault(scope_id, []).append(
            ScopeCluster(cid, units, drawn.reading, len(search.members(index, cid)))
        )
    scopes = [Scope(s, tuple(c)) for s, c in sorted(by_scope.items())]
    if not any(scope.units for scope in scopes):
        raise DataError(
            f"no cluster of {cfg.manifest} has a member to read; check placements_dir "
            "or raise limit_clusters"
        )
    per_cluster = cfg.naming.candidates_per_cluster * cfg.naming.rounds
    estimate = sum(
        support_steps.estimate_decisions(
            per_cluster * len(scope.clusters),
            support_steps.passage_count(scope.units, texts, settings=cfg.support),
        )
        for scope in scopes
    )
    support_steps.check_decisions(estimate, settings=cfg.support)
    writer = WriterFactory.from_config(cfg.writer)
    decider = DeciderFactory.from_config(cfg.decider)
    first = next(scope.units[0] for scope in scopes if scope.units)
    _check_models(writer, decider, prompts, texts[first.representative_id], cfg)

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    start_s = time.perf_counter()
    log.info("naming_started", scopes=len(scopes), decisions_at_most=estimate)
    results = []
    for scope in scopes:
        result = loop.name_scope(
            scope,
            texts,
            writer=writer,
            decider=decider,
            prompts=prompts,
            naming=cfg.naming,
            support=cfg.support,
            info=info,
            with_sources=manifest.messages.source_column is not None,
            concurrency=cfg.concurrency,
            rngs=generators,
        )
        log.info(
            "scope_named",
            scope=scope.id,
            clusters=len(scope.clusters),
            families=len(scope.units),
            candidates=len(result.candidates),
        )
        results.append(result)
    scoped = {c.cluster_id: r for r in results for c in r.scope.clusters}
    clusters = [
        steps.cluster_figures(cid, len(search.members(index, cid)), scoped.get(cid))
        for cid in cluster_ids
    ]
    summary = steps.summarise(
        results, clusters, elapsed_s=time.perf_counter() - start_s
    )
    report.write(results, clusters, summary, run_dir)
    log.info(
        "name_clusters_finished",
        run_dir=str(run_dir),
        writer=writer.kind,
        decider=decider.kind,
        decisions=summary.decisions,
        elapsed_s=round(summary.elapsed_s, 1),
    )

    _echo(summary, run_dir)


def _echo(summary: steps.Summary, run_dir: Path) -> None:
    """Print the run's coverage, its candidates by status and what it cost."""
    click.echo(
        f"{summary.scopes} scopes, {summary.clusters_read} clusters read; coverage: "
        f"{_share(summary.family_coverage)} of families read, "
        f"{_share(summary.message_coverage)} of member messages"
    )
    statuses = ", ".join(f"{n} {s}" for s, n in summary.candidates.items())
    reasons = ", ".join(f"{n} {r}" for r, n in summary.review_reasons.items())
    click.echo(f"candidates: {statuses}" + (f" (review: {reasons})" if reasons else ""))
    rate = summary.decisions_per_s
    click.echo(
        f"{summary.writer_calls} writer calls, {summary.decisions} System 1 decisions "
        f"({'undefined' if rate is None else f'{rate:.1f}'} per second), "
        f"{summary.elapsed_s:.0f} s"
    )
    click.echo(f"results in {run_dir}")


def _check_models(
    writer: Writer[Any],
    decider: Decider[Any],
    prompts: steps.Prompts,
    text: str,
    cfg: NameClustersConfig,
) -> None:
    """Raise a user error unless the writer and the decider each answer once."""
    try:
        writer.write(
            steps.propose_request(prompts.propose, [text], settings=cfg.naming)
        )
    except WriteFailed as err:
        raise ConfigError(
            f"the writer gave no usable reply to a first request: {err.reason}; "
            "check the writer settings or credentials"
        ) from err
    except WriteRefused:
        pass  # A refusal of one request says nothing about the others.
    try:
        decider.decide_all(
            text[: cfg.support.passage_chars], [states_question("a first check")]
        )
    except DecisionFailed as err:
        raise ConfigError(
            f"the decider gave no answer to a first item: {err.reason}; check the "
            "decider settings, its server or credentials"
        ) from err
    except DecisionRefused:
        pass  # A refusal of one item says nothing about the others.


def _share(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.0%}"

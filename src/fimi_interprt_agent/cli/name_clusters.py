"""`fimi-interprt-agent-name-clusters`: propose narratives, assign texts, select a set.

Usage:

    fimi-interprt-agent-name-clusters    # runs/stored_run/manifest.json, free kinds
    fimi-interprt-agent-name-clusters manifest=PATH placements_dir=PATH writer=haiku
        decider=systemone decider.model=MODEL run_name=trial    # one line

    fimi-interprt-agent-name-clusters ... support.confirm=true decider@system_two=haiku
                      # System 2 then confirms what System 1 found

Writes runs/RUN_NAME/ with the resolved config, its provenance, narratives.parquet,
assignments.parquet, clusters.parquet, trace.jsonl and summary.json.
"""

import logging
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
from fimi_interprt_agent.pipeline.steps.naming import report, stage, steps
from fimi_interprt_agent.pipeline.steps.sampling import report as sampling_report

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

    prepared = stage.prepare(
        index,
        texts,
        cluster_ids,
        placements=placements,
        sampling=cfg.sampling,
        naming=cfg.naming,
        support=cfg.support,
        prompts=prompts,
        writer_model=steps.model_name(cfg.writer.model_dump(mode="json")),
        decider_model=steps.model_name(cfg.decider.model_dump(mode="json")),
        seed=cfg.seed,
    )
    writer = WriterFactory.from_config(cfg.writer)
    decider = DeciderFactory.from_config(cfg.decider)
    system_two = (
        DeciderFactory.from_config(cfg.system_two) if cfg.support.confirm else None
    )
    first = next(scope.units[0] for scope in prepared.scopes if scope.units)
    _check_models(
        writer, (decider, system_two), prompts, texts[first.representative_id], cfg
    )

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    summary = stage.name(
        prepared,
        index,
        texts,
        info,
        writer=writer,
        decider=decider,
        prompts=prompts,
        naming=cfg.naming,
        support=cfg.support,
        with_sources=manifest.messages.source_column is not None,
        concurrency=cfg.concurrency,
        max_failed_share=cfg.max_failed_share,
        run_dir=run_dir,
    ).summary
    confirmed = None
    if system_two is not None:
        confirmed = stage.confirm(
            run_dir, texts, info, decider=system_two, support=cfg.support
        )
        report.add_to_summary(run_dir, "confirm", confirmed)
    log.info(
        "name_clusters_finished",
        run_dir=str(run_dir),
        writer=writer.kind,
        decider=decider.kind,
        decisions=summary.decisions,
        elapsed_s=round(summary.elapsed_s, 1),
    )

    _echo(summary, run_dir, confirmed)


def _echo(
    summary: steps.Summary, run_dir: Path, confirmed: steps.ConfirmFigures | None
) -> None:
    """Print the run's coverage, its candidates by status and what it cost.

    `confirmed` holds the confirmation's figures; None: it did not run.
    """
    click.echo(
        f"{summary.scopes} scopes, {summary.clusters_read} clusters read; coverage: "
        f"{_share(summary.family_coverage)} of families read, "
        f"{_share(summary.message_coverage)} of member messages"
    )
    statuses = ", ".join(f"{n} {s}" for s, n in summary.candidates.items())
    reasons = ", ".join(f"{n} {r}" for r, n in summary.review_reasons.items())
    click.echo(f"candidates: {statuses}" + (f" (review: {reasons})" if reasons else ""))
    for kind, by_status in summary.candidates_by_kind.items():
        if any(by_status.values()):
            shares = summary.coverage_by_kind[kind]
            click.echo(
                f"  {kind}: "
                + ", ".join(f"{n} {s}" for s, n in by_status.items())
                + f"; coverage {_share(shares.family_coverage)} of families"
            )
    if summary.unclustered_read:
        click.echo(
            f"texts in no cluster: {summary.unclustered_read} families read, "
            f"{_share(summary.unclustered_coverage)} covered"
        )
    stages = summary.decisions_by_stage
    rate = summary.decisions_per_s
    click.echo(
        f"{summary.writer_calls} writer calls, {summary.decisions} System 1 decisions "
        f"(stage A {stages.stage_a}, stage B {stages.stage_b}, in no cluster "
        f"{stages.unclustered}; "
        f"{'undefined' if rate is None else f'{rate:.1f}'} per second), "
        f"{summary.elapsed_s:.0f} s"
    )
    if summary.incomplete:
        click.echo(
            f"{summary.incomplete} selected narratives incomplete: their comparison "
            "with the rest of their topic did not fit support.max_decisions"
        )
    if summary.sampled:
        click.echo(
            f"{summary.sampled} selected narratives sampled: compared with only a "
            "sample of the rest of their topic (support.stage_b_sample_share)"
        )
    if confirmed is not None:
        click.echo(steps.confirm_line(confirmed))
    click.echo(f"results in {run_dir}")


def _check_models(
    writer: Writer[Any],
    deciders: tuple[Decider[Any], Decider[Any] | None],
    prompts: steps.Prompts,
    text: str,
    cfg: NameClustersConfig,
) -> None:
    """Raise a user error unless the writer and each decider answer once.

    `deciders` are System 1 and System 2, None when it is not asked.
    """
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
    for key, decider in zip(("decider", "system_two"), deciders, strict=True):
        if decider is None:
            continue
        try:
            decider.decide_all(
                text[: cfg.support.passage_chars], [states_question("a first check")]
            )
        except DecisionFailed as err:
            raise ConfigError(
                f"the {key} decider gave no answer to a first item: {err.reason}; "
                f"check the {key} settings, its server or credentials"
            ) from err
        except DecisionRefused:
            pass  # A refusal of one item says nothing about the others.


def _share(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.0%}"

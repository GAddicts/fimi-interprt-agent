"""`fimi-interprt-agent-name-clusters`: write and test one sentence per cluster.

Usage:

    fimi-interprt-agent-name-clusters    # runs/stored_run/manifest.json, free kinds
    fimi-interprt-agent-name-clusters manifest=PATH writer=haiku decider=systemone
        decider.model=MODEL limit_clusters=12 run_name=trial    # one line

Writes runs/RUN_NAME/ with the resolved config, its provenance, narratives.parquet,
trace.jsonl and summary.json.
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
from fimi_interprt_agent.pipeline.steps.naming import loop, report, steps
from fimi_interprt_agent.pipeline.steps.sampling import report as sampling_report
from fimi_interprt_agent.pipeline.steps.sampling import sets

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
    cluster_ids = sorted(index.cluster_codes)[: cfg.limit_clusters]
    if not cluster_ids:
        raise DataError(
            f"no message of {cfg.manifest} belongs to a cluster; "
            "point manifest at a run whose messages table has cluster ids"
        )
    prompts = report.read_prompts(paths.PROMPTS_DIR)
    # One generator per cluster draws its sets and then splits its rejected members.
    generators = {cid: sets.cluster_rng(cfg.seed, cid) for cid in cluster_ids}
    samples = [
        sets.draw(index, texts, cid, settings=cfg.sampling, rng=generators[cid])
        for cid in cluster_ids
    ]
    writer = WriterFactory.from_config(cfg.writer)
    reader = DeciderFactory.from_config(cfg.decider)
    reading = [texts[message_id] for s in samples for message_id in s.reading]
    _check_models(writer, reader, prompts, reading)

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    start = time.perf_counter()
    results = []
    for sample in samples:
        result = loop.name_cluster(
            sample,
            texts,
            writer=writer,
            reader=reader,
            prompts=prompts,
            settings=cfg.naming,
            concurrency=cfg.concurrency,
            rng=generators[sample.cluster_id],
        )
        log.info(
            "cluster_named",
            cluster_id=result.cluster_id,
            outcome=result.outcome,
            model_calls=result.model_calls,
        )
        results.append(result)
    summary = report.write(results, run_dir)
    elapsed_s = time.perf_counter() - start
    log.info(
        "name_clusters_finished",
        run_dir=str(run_dir),
        writer=writer.kind,
        decider=reader.kind,
        clusters=len(results),
        model_calls=summary.model_calls,
        elapsed_s=round(elapsed_s, 1),
    )

    outcomes = ", ".join(f"{n} {o}" for o, n in summary.clusters.items() if n)
    click.echo(f"{len(results)} clusters: {outcomes}")
    click.echo(
        f"median coverage {_number(summary.median_coverage)}, "
        f"median specificity {_number(summary.median_specificity)}, "
        f"median words {_number(summary.median_words)}"
    )
    click.echo(
        f"{summary.length_failed} clusters off length, "
        f"{summary.attribution_flagged} flagged for attribution"
    )
    click.echo(
        f"{summary.writer_calls} writer and {summary.reader_calls} reader calls "
        f"({summary.reader_unanswered} unanswered), {summary.input_tokens} input "
        f"and {summary.output_tokens} output tokens, {elapsed_s:.0f} s"
    )
    click.echo(f"results in {run_dir}")


def _check_models(
    writer: Writer[Any],
    reader: Decider[Any],
    prompts: steps.Prompts,
    reading: list[str],
) -> None:
    """Raise a user error unless the writer and the reader each answer once."""
    if not reading:
        raise DataError(
            "no cluster has enough messages to read; lower sampling.min_families or "
            "raise limit_clusters"
        )
    try:
        writer.write(steps.name_request(prompts.name, reading[:1]))
    except WriteFailed as err:
        raise ConfigError(
            f"the writer gave no usable reply to a first request: {err.reason}; "
            "check the writer settings or credentials"
        ) from err
    except WriteRefused:
        pass  # A refusal of one request says nothing about the others.
    try:
        reader.decide(reading[0], states_question("a first check"))
    except DecisionFailed as err:
        raise ConfigError(
            f"the decider gave no answer to a first item: {err.reason}; check the "
            "decider settings, its server or credentials"
        ) from err
    except DecisionRefused:
        pass  # A refusal of one item says nothing about the others.


def _number(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.2f}"

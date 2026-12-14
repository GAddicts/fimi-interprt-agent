"""`fimi-interprt-agent-place-clusters`: place each cluster in a taxonomy or drop it.

Usage:

    fimi-interprt-agent-place-clusters    # runs/stored_run/manifest.json, free kinds
    fimi-interprt-agent-place-clusters manifest=PATH taxonomy=PATH
        decider@system_one=systemone system_one.model=MODEL
        placement.ask_system_two=true decider@system_two=haiku run_name=trial
                                               # one line

System 2 is built, checked and called only with placement.ask_system_two=true; by
default no key or System 2 setting is used.

Writes runs/RUN_NAME/ with the resolved config, its provenance, placements.parquet,
message_topics.parquet (messages in no cluster with a null cluster id, unless
read_unclustered=false) and summary.json.
"""

import logging
import time
from collections.abc import Sequence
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
from fimi_interprt_agent.pipeline.models.decisions import asking
from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderFactory,
    DecisionFailed,
    DecisionRefused,
    Question,
)
from fimi_interprt_agent.pipeline.steps.placement import loop, report, steps
from fimi_interprt_agent.pipeline.steps.sampling import families, sets
from fimi_interprt_agent.pipeline.steps.sampling import report as sampling_report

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
    system_one = DeciderFactory.from_config(cfg.system_one)
    system_two = (
        DeciderFactory.from_config(cfg.system_two)
        if cfg.placement.ask_system_two
        else None
    )
    question = steps.topic_question(taxonomy, with_examples=cfg.placement.with_examples)
    first_text = texts[search.members(index, cluster_ids[0])[0]]
    _check_decider(system_one, key="system_one", text=first_text, question=question)
    if system_two is not None:
        _check_decider(system_two, key="system_two", text=first_text, question=question)

    count = cfg.placement.messages_per_cluster
    samples: dict[str, list[str]] = {}
    found: dict[str, tuple[families.Family, ...]] = {}
    for cid in cluster_ids:
        drawn = sets.draw(
            index,
            texts,
            cid,
            settings=cfg.sampling,
            rng=sets.cluster_rng(cfg.seed, cid),
        )
        # A cluster too small for a reading set is read from its first members.
        ids = drawn.reading or search.members(index, cid)
        samples[cid] = [texts[message_id] for message_id in ids[:count]]
        found[cid] = families.group(
            index,
            texts,
            cid,
            duplicate_similarity=cfg.sampling.duplicate_similarity,
        )

    reading: dict[str | None, Sequence[families.Family]] = {**found}
    if cfg.read_unclustered:
        alone = manifest_loading.unclustered(manifest)
        if alone:
            reading[None] = families.group_texts(alone, texts)

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    start_s = time.perf_counter()
    log.info(
        "members_reading",
        clusters=len(cluster_ids),
        families=sum(len(f) for f in found.values()),
        unclustered_families=len(reading.get(None, ())),
    )
    readings = loop.read_members(
        reading,
        texts,
        taxonomy=taxonomy,
        system_one=system_one,
        with_examples=cfg.placement.with_examples,
        passage_chars=cfg.placement.passage_chars,
        concurrency=cfg.concurrency,
    )
    read_elapsed_s = time.perf_counter() - start_s
    asking.check_failed(
        sum(r.failed for r in readings.values()),
        sum(r.calls for r in readings.values()),
        phase="reading the topics of members and of messages in no cluster",
        max_share=cfg.max_failed_share,
    )
    placements = []
    for cid in cluster_ids:
        placement = loop.place_cluster(
            cid,
            readings[cid],
            sample=samples[cid],
            texts=texts,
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
            on_topic_count=placement.on_topic_count,
        )
        placements.append(placement)
    messages = [m for cid in cluster_ids for m in readings[cid].messages]
    unclustered = readings[None].messages if None in readings else ()
    summary = report.write(
        placements,
        messages,
        run_dir,
        read_elapsed_s=read_elapsed_s,
        unclustered=unclustered,
    )
    elapsed_s = time.perf_counter() - start_s
    log.info(
        "place_clusters_finished",
        run_dir=str(run_dir),
        system_one=system_one.kind,
        system_two=None if system_two is None else system_two.kind,
        clusters=len(placements),
        system_two_calls=summary.system_two_calls,
        elapsed_s=round(elapsed_s, 1),
    )

    _echo(summary, read_elapsed_s=read_elapsed_s, elapsed_s=elapsed_s)
    click.echo(f"results in {run_dir}")


def _echo(summary: steps.Summary, *, read_elapsed_s: float, elapsed_s: float) -> None:
    """Print the run's clusters by outcome, what System 1 read and what it cost."""
    outcomes = ", ".join(f"{n} {o}" for o, n in summary.clusters.items() if n)
    click.echo(f"{sum(summary.clusters.values())} clusters: {outcomes}")
    click.echo(f"unsure clusters: {summary.clusters['unsure']}")
    if summary.unclustered_read:
        click.echo(
            f"messages in no cluster: {summary.unclustered_read} answered, "
            f"{summary.unclustered_on_topic} on a topic"
        )
    alone = summary.system_one_only_share
    on_topic = summary.on_topic_share
    click.echo(
        "decided by System 1 alone: "
        + ("undefined" if alone is None else f"{alone:.0%}")
        + "; member messages on a topic: "
        + ("undefined" if on_topic is None else f"{on_topic:.0%}")
    )
    rate = summary.decisions_per_s
    click.echo(
        f"System 1 read {summary.families} families of {summary.members_read} "
        f"members in {read_elapsed_s:.0f} s: "
        + ("undefined" if rate is None else f"{rate:.1f}")
        + " decisions per second"
    )
    click.echo(
        f"{summary.system_one_calls} System 1 and {summary.system_two_calls} System 2 "
        f"calls, {summary.input_tokens} input and {summary.output_tokens} output "
        f"tokens, {elapsed_s:.0f} s"
    )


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

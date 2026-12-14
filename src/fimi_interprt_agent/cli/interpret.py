"""`fimi-interprt-agent-interpret`: place, name, quote and summarise in one run.

Usage:

    fimi-interprt-agent-interpret    # runs/stored_run/manifest.json, free kinds
    fimi-interprt-agent-interpret manifest=PATH taxonomy=PATH
        decider@system_one=systemone system_one.model=MODEL writer=haiku
        run_name=trial    # one line
    fimi-interprt-agent-interpret manifest=PATH narratives_dir=PATH ...
                      # only evidence and summary, from a naming run

Writes runs/RUN_NAME/ with the resolved config, its provenance, placements.parquet,
message_topics.parquet, narratives.parquet, assignments.parquet, evidence.parquet,
clusters.parquet, trace.jsonl and summary.json.
"""

import logging
import shutil
import time
from collections.abc import Mapping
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
from fimi_interprt_agent.config import InterpretConfig
from fimi_interprt_agent.pipeline.inputs.index import loading as index_loading
from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.index.search import MessageIndex
from fimi_interprt_agent.pipeline.inputs.manifests import loading as manifest_loading
from fimi_interprt_agent.pipeline.inputs.taxonomies import loading as taxonomy_loading
from fimi_interprt_agent.pipeline.inputs.taxonomies.schema import Taxonomy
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
from fimi_interprt_agent.pipeline.steps.evidence import loop as evidence_loop
from fimi_interprt_agent.pipeline.steps.evidence import report as evidence_report
from fimi_interprt_agent.pipeline.steps.evidence import steps as evidence_steps
from fimi_interprt_agent.pipeline.steps.naming import loop as naming_loop
from fimi_interprt_agent.pipeline.steps.naming import report as naming_report
from fimi_interprt_agent.pipeline.steps.naming import steps as naming_steps
from fimi_interprt_agent.pipeline.steps.naming.steps import Scope, ScopeCluster
from fimi_interprt_agent.pipeline.steps.placement import loop as placement_loop
from fimi_interprt_agent.pipeline.steps.placement import report as placement_report
from fimi_interprt_agent.pipeline.steps.sampling import families, sets
from fimi_interprt_agent.pipeline.steps.sampling import report as sampling_report
from fimi_interprt_agent.pipeline.steps.summary import loop as summary_loop
from fimi_interprt_agent.pipeline.steps.summary import report as summary_report
from fimi_interprt_agent.pipeline.steps.summary import steps as summary_steps
from fimi_interprt_agent.pipeline.steps.support import steps as support_steps
from fimi_interprt_agent.pipeline.steps.support.steps import MessageInfo

# Loads .env and sets PROJECT_ROOT for ${oc.env:...} in configs.
rootutils.setup_root(__file__, indicator=".project-root")

log = structlog.stdlib.get_logger()

_PLACEMENT_TABLES = ("placements.parquet", "message_topics.parquet")
_NAMING_TABLES = ("narratives.parquet", "assignments.parquet", "clusters.parquet")


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="interpret")
@cli_boundary
def main(dict_cfg: DictConfig) -> None:
    cfg = InterpretConfig.from_hydra(dict_cfg)
    configure_logging(level=cfg.log_level, fmt=cfg.log_format)
    # The HTTP clients log every request; nuikit has no hook for third-party loggers.
    if cfg.log_level != "debug":
        for name in ("httpx", "httpx2"):
            logging.getLogger(name).setLevel(logging.WARNING)
    seeding.seed_everything(cfg.seed, deterministic=cfg.deterministic)
    manifest = manifest_loading.read(cfg.manifest, root=cfg.root or paths.ROOT)
    texts = sampling_report.read_texts(manifest)
    info = naming_report.read_info(manifest)
    placements_from = cfg.placements_dir or cfg.narratives_dir
    if cfg.narratives_dir is not None:
        evidence_report.read_narratives(cfg.narratives_dir)
        evidence_report.read_supporters(cfg.narratives_dir, texts)
    if placements_from is not None and cfg.narratives_dir is None:
        naming_report.read_placements(placements_from)
    prompt = summary_report.read_prompt(paths.PROMPTS_DIR)
    prompts = naming_report.read_prompts(paths.PROMPTS_DIR)
    index = None
    cluster_ids: list[str] = []
    if cfg.narratives_dir is None:
        index = index_loading.load(manifest)
        cluster_ids = sorted(index.cluster_codes)[: cfg.limit_clusters]
        if not cluster_ids:
            raise DataError(
                f"no message of {cfg.manifest} belongs to a cluster; "
                "point manifest at a run whose messages table has cluster ids"
            )
    writer = WriterFactory.from_config(cfg.writer)
    system_one = DeciderFactory.from_config(cfg.system_one)
    system_two = (
        DeciderFactory.from_config(cfg.system_two)
        if cfg.placement.ask_system_two and placements_from is None
        else None
    )
    taxonomy = taxonomy_loading.load(cfg.taxonomy) if placements_from is None else None
    _check_models(
        writer,
        (system_one, system_two),
        prompt=prompt,
        text=next(iter(texts.values()), ""),
        settings=(cfg.summary, cfg.support.passage_chars),
    )

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    stages: dict[str, Mapping[str, Any]] = {}
    if placements_from is not None:
        _copy(placements_from, run_dir, _PLACEMENT_TABLES)
        stages["placement"] = {"reused_from": str(placements_from)}
    elif index is not None and taxonomy is not None:
        stages["placement"] = _place(
            cfg,
            index,
            texts,
            cluster_ids,
            taxonomy=taxonomy,
            deciders=(system_one, system_two),
            run_dir=run_dir,
        )
    if index is None:
        narratives_dir = cfg.narratives_dir or run_dir
        _copy(narratives_dir, run_dir, _NAMING_TABLES)
        summary_report.copy_trace(
            narratives_dir / summary_report.TRACE_FILE,
            run_dir / summary_report.TRACE_FILE,
        )
        stages["naming"] = {"reused_from": str(narratives_dir)}
    else:
        stages["naming"] = _name(
            cfg,
            index,
            texts,
            info,
            cluster_ids,
            models=(writer, system_one),
            prompts=prompts,
            with_sources=manifest.messages.source_column is not None,
            run_dir=run_dir,
        )
    stages.update(
        _interpret(
            cfg,
            texts,
            info,
            models=(writer, system_one),
            prompts=(prompt, prompts),
            run_dir=run_dir,
        )
    )
    summary_report.write_run_summary(stages, run_dir)
    log.info("interpret_finished", run_dir=str(run_dir))
    _echo(stages, run_dir)


# TODO: move _place and _name into the package once the branch that changes naming and
# placement merges; until then the two commands' wiring is repeated here (CONTRIBUTING,
# Deviations).
def _place(
    cfg: InterpretConfig,
    index: MessageIndex,
    texts: Mapping[str, str],
    cluster_ids: list[str],
    *,
    taxonomy: Taxonomy,
    deciders: tuple[Decider[Any], Decider[Any] | None],
    run_dir: Path,
) -> dict[str, Any]:
    """Place every cluster as `place-clusters` does; return the stage's figures.

    `deciders` are System 1 and, only when it is asked, System 2.
    """
    system_one, system_two = deciders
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
            index, texts, cid, duplicate_similarity=cfg.sampling.duplicate_similarity
        )
    start_s = time.perf_counter()
    readings = placement_loop.read_members(
        found,
        texts,
        taxonomy=taxonomy,
        system_one=system_one,
        with_examples=cfg.placement.with_examples,
        passage_chars=cfg.placement.passage_chars,
        concurrency=cfg.concurrency,
    )
    read_elapsed_s = time.perf_counter() - start_s
    placements = [
        placement_loop.place_cluster(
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
        for cid in cluster_ids
    ]
    messages = [m for cid in cluster_ids for m in readings[cid].messages]
    summary = placement_report.write(
        placements, messages, run_dir, read_elapsed_s=read_elapsed_s
    )
    log.info("clusters_placed", clusters=len(placements))
    return summary_report.stage_figures(
        summary, elapsed_s=time.perf_counter() - start_s
    )


def _name(
    cfg: InterpretConfig,
    index: MessageIndex,
    texts: Mapping[str, str],
    info: Mapping[str, MessageInfo],
    cluster_ids: list[str],
    *,
    models: tuple[Writer[Any], Decider[Any]],
    prompts: naming_steps.Prompts,
    with_sources: bool,
    run_dir: Path,
) -> dict[str, Any]:
    """Name the placed clusters as `name-clusters` does; return the stage's figures.

    `models` are the writer and System 1.

    Raises:
        ConfigError: The estimate of System 1 decisions is above the limit.
        DataError: No placed cluster has a member to read.
    """
    placements = naming_report.read_placements(run_dir)
    generators = {cid: sets.cluster_rng(cfg.seed, cid) for cid in cluster_ids}
    by_scope: dict[str, list[ScopeCluster]] = {}
    for cid in cluster_ids:
        scope_id = naming_steps.scope_of(cid, placements)
        if scope_id is None:
            continue
        drawn = sets.draw(index, texts, cid, settings=cfg.sampling, rng=generators[cid])
        found = families.group(
            index, texts, cid, duplicate_similarity=cfg.sampling.duplicate_similarity
        )
        units = naming_steps.units_in_scope(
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
            f"no placed cluster of {cfg.manifest} has a member to read; check the "
            "taxonomy or raise limit_clusters"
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
    writer, decider = models
    start_s = time.perf_counter()
    results = [
        naming_loop.name_scope(
            scope,
            texts,
            writer=writer,
            decider=decider,
            prompts=prompts,
            naming=cfg.naming,
            support=cfg.support,
            info=info,
            with_sources=with_sources,
            concurrency=cfg.concurrency,
            rngs=generators,
        )
        for scope in scopes
    ]
    scoped = {c.cluster_id: r for r in results for c in r.scope.clusters}
    clusters = [
        naming_steps.cluster_figures(
            cid, len(search.members(index, cid)), scoped.get(cid)
        )
        for cid in cluster_ids
    ]
    elapsed_s = time.perf_counter() - start_s
    summary = naming_steps.summarise(results, clusters, elapsed_s=elapsed_s)
    naming_report.write(results, clusters, summary, run_dir)
    log.info(
        "clusters_named",
        scopes=len(scopes),
        candidates=sum(summary.candidates.values()),
    )
    return summary_report.stage_figures(summary, elapsed_s=elapsed_s)


def _interpret(
    cfg: InterpretConfig,
    texts: Mapping[str, str],
    info: Mapping[str, MessageInfo],
    *,
    models: tuple[Writer[Any], Decider[Any]],
    prompts: tuple[naming_steps.Prompt, naming_steps.Prompts],
    run_dir: Path,
) -> dict[str, Mapping[str, Any]]:
    """Quote and summarise the run's narratives, write them, return the figures.

    `models` are the writer and System 1; `prompts` the summary's and naming's.
    """
    writer, system_one = models
    prompt, naming_prompts = prompts
    narratives = evidence_report.read_narratives(run_dir)
    supporters = evidence_report.read_supporters(run_dir, texts)
    quoted = [n for n in narratives if evidence_steps.is_quoted(n)]
    start_s = time.perf_counter()
    evidence = evidence_loop.gather(
        quoted,
        supporters,
        texts,
        info,
        decider=system_one,
        settings=cfg.evidence,
        narratives_per_request=cfg.support.narratives_per_request,
        keep=max(cfg.evidence.quotes_per_narrative, cfg.summary.quotes_shown),
        concurrency=cfg.concurrency,
    )
    evidence_figures = evidence_steps.summarise(
        evidence, elapsed_s=time.perf_counter() - start_s
    )
    log.info("evidence_gathered", narratives=len(evidence))
    start_s = time.perf_counter()
    by_id = {e.narrative_id: e for e in evidence}
    results, trace = [], []
    for n in quoted:
        if not summary_steps.is_summarised(n.status):
            continue
        result, records = summary_loop.summarise_one(
            n,
            by_id[n.id].quotes,
            writer=writer,
            prompt=prompt,
            phrases=naming_prompts.attribution,
            settings=cfg.summary,
        )
        log.info("narrative_summarised", narrative_id=n.id, status=result.status)
        results.append(result)
        trace.extend(records)
    summary_elapsed_s = time.perf_counter() - start_s
    summary_figures = summary_steps.summarise(results, elapsed_s=summary_elapsed_s)
    narratives_path = run_dir / evidence_report.NARRATIVES_FILE
    summary_report.write_narratives(
        evidence, results, source=narratives_path, dest=narratives_path
    )
    evidence_report.write_evidence(
        evidence, info, run_dir / evidence_report.EVIDENCE_FILE
    )
    summary_report.append_trace(trace, run_dir / summary_report.TRACE_FILE)
    return {
        "evidence": summary_report.stage_figures(
            evidence_figures, elapsed_s=evidence_figures.elapsed_s
        ),
        "summary": summary_report.stage_figures(
            summary_figures, elapsed_s=summary_elapsed_s
        ),
    }


def _copy(source: Path, run_dir: Path, names: tuple[str, ...]) -> None:
    """Copy the tables of an earlier run that it has into `run_dir`."""
    for name in names:
        if (source / name).is_file():
            shutil.copyfile(source / name, run_dir / name)


def _check_models(
    writer: Writer[Any],
    deciders: tuple[Decider[Any], Decider[Any] | None],
    *,
    prompt: naming_steps.Prompt,
    text: str,
    settings: tuple[summary_steps.SummaryConfig, int],
) -> None:
    """Raise a user error unless the writer and each decider answer once.

    `deciders` are System 1 and System 2, None when it is not asked; `settings`
    are the summary's and the length of a passage.
    """
    summary, passage_chars = settings
    try:
        writer.write(
            summary_steps.request(prompt, "a first check", [], settings=summary)
        )
    except WriteFailed as err:
        raise ConfigError(
            f"the writer gave no usable reply to a first request: {err.reason}; "
            "check the writer settings or credentials"
        ) from err
    except WriteRefused:
        pass  # A refusal of one request says nothing about the others.
    for key, decider in zip(("system_one", "system_two"), deciders, strict=True):
        if decider is None:
            continue
        try:
            decider.decide_all(text[:passage_chars], [states_question("a first check")])
        except DecisionFailed as err:
            raise ConfigError(
                f"the {key} decider gave no answer to a first item: {err.reason}; "
                f"check the {key} settings, its server or credentials"
            ) from err
        except DecisionRefused:
            pass  # A refusal of one item says nothing about the others.


def _echo(stages: Mapping[str, Mapping[str, Any]], run_dir: Path) -> None:
    """Print each stage's outcome and what it cost."""
    for stage in ("placement", "naming"):
        figures = stages[stage]
        if "reused_from" in figures:
            click.echo(f"{stage}: reused from {figures['reused_from']}")
        else:
            click.echo(f"{stage}: {figures['wall_s']:.0f} s")
    evidence, summary = stages["evidence"], stages["summary"]
    statuses = ", ".join(f"{n} {s}" for s, n in evidence["statuses"].items())
    rate = evidence["decisions_per_s"]
    per_s = "undefined" if rate is None else f"{rate:.1f}"
    click.echo(
        f"evidence for {evidence['narratives']} narratives: {statuses}; "
        f"median quotes {evidence['median_quotes']}; {evidence['calls']} System 1 "
        f"calls, {evidence['decisions']} decisions ({per_s} per second)"
    )
    written = ", ".join(f"{n} {s}" for s, n in summary["statuses"].items())
    failed = ", ".join(f"{n} {c}" for c, n in summary["checks_failed"].items())
    first = ", ".join(f"{n} {c}" for c, n in summary["first_checks_failed"].items())
    click.echo(
        f"summaries for {summary['narratives']} narratives: {written}; "
        f"words median {summary['median_words']}, max {summary['max_words']}; "
        f"failing at first: {first}; kept failing: {failed}; "
        f"{summary['retried']} asked again; {summary['writer_calls']} "
        f"writer calls, {summary['input_tokens']} input and "
        f"{summary['output_tokens']} output tokens"
    )
    click.echo(f"results in {run_dir}")

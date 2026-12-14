"""`fimi-interprt-agent-interpret`: place, name, quote and summarise in one run.

Usage:

    fimi-interprt-agent-interpret    # runs/stored_run/manifest.json, free kinds
    fimi-interprt-agent-interpret manifest=PATH taxonomy=PATH
        decider@system_one=systemone system_one.model=MODEL writer=haiku
        run_name=trial    # one line
    fimi-interprt-agent-interpret manifest=PATH narratives_dir=PATH ...
                      # only evidence and summary, from a naming run
    fimi-interprt-agent-interpret manifest=PATH narratives_dir=PATH
        support.confirm=true decider@system_two=haiku ...
                      # System 2 confirms a finished run, then evidence and summary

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
from fimi_interprt_agent.pipeline.inputs.index.search import MessageIndex
from fimi_interprt_agent.pipeline.inputs.manifests import loading as manifest_loading
from fimi_interprt_agent.pipeline.inputs.manifests.schema import Manifest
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
from fimi_interprt_agent.pipeline.steps.naming import report as naming_report
from fimi_interprt_agent.pipeline.steps.naming import stage as naming_stage
from fimi_interprt_agent.pipeline.steps.naming import steps as naming_steps
from fimi_interprt_agent.pipeline.steps.placement import stage as placement_stage
from fimi_interprt_agent.pipeline.steps.sampling import report as sampling_report
from fimi_interprt_agent.pipeline.steps.summary import loop as summary_loop
from fimi_interprt_agent.pipeline.steps.summary import report as summary_report
from fimi_interprt_agent.pipeline.steps.summary import steps as summary_steps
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
    system_two = _system_two(cfg, placements_from)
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
            manifest,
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
    finished, confirmed = _interpret(
        cfg,
        texts,
        info,
        models=(writer, system_one, system_two),
        prompts=(prompt, prompts),
        run_dir=run_dir,
    )
    stages.update(finished)
    summary_report.write_run_summary(stages, run_dir)
    log.info("interpret_finished", run_dir=str(run_dir))
    _echo(stages, run_dir, confirmed)


def _system_two(
    cfg: InterpretConfig, placements_from: Path | None
) -> Decider[Any] | None:
    """Return System 2 when placement or confirmation asks it; None otherwise."""
    placing = cfg.placement.ask_system_two and placements_from is None
    if placing or cfg.support.confirm:
        return DeciderFactory.from_config(cfg.system_two)
    return None


def _place(
    cfg: InterpretConfig,
    manifest: Manifest,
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
    prepared = placement_stage.prepare(
        manifest,
        index,
        texts,
        cluster_ids,
        sampling=cfg.sampling,
        placement=cfg.placement,
        seed=cfg.seed,
        read_unclustered=cfg.read_unclustered,
    )
    placed = placement_stage.place(
        prepared,
        texts,
        taxonomy=taxonomy,
        system_one=system_one,
        system_two=system_two,
        settings=cfg.placement,
        concurrency=cfg.concurrency,
        max_failed_share=cfg.max_failed_share,
        run_dir=run_dir,
    )
    log.info("clusters_placed", clusters=len(placed.placements))
    return summary_report.stage_figures(placed.summary, elapsed_s=placed.elapsed_s)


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
    start_s = time.perf_counter()
    prepared = naming_stage.prepare(
        index,
        texts,
        cluster_ids,
        placements=naming_report.read_placements(run_dir),
        sampling=cfg.sampling,
        naming=cfg.naming,
        support=cfg.support,
        prompts=prompts,
        writer_model=naming_steps.model_name(cfg.writer.model_dump(mode="json")),
        decider_model=naming_steps.model_name(cfg.system_one.model_dump(mode="json")),
        seed=cfg.seed,
    )
    writer, decider = models
    named = naming_stage.name(
        prepared,
        index,
        texts,
        info,
        writer=writer,
        decider=decider,
        prompts=prompts,
        naming=cfg.naming,
        support=cfg.support,
        with_sources=with_sources,
        concurrency=cfg.concurrency,
        max_failed_share=cfg.max_failed_share,
        run_dir=run_dir,
    )
    log.info(
        "clusters_named",
        scopes=len(prepared.scopes),
        candidates=sum(named.summary.candidates.values()),
    )
    return summary_report.stage_figures(
        named.summary, elapsed_s=time.perf_counter() - start_s
    )


def _interpret(
    cfg: InterpretConfig,
    texts: Mapping[str, str],
    info: Mapping[str, MessageInfo],
    *,
    models: tuple[Writer[Any], Decider[Any], Decider[Any] | None],
    prompts: tuple[naming_steps.Prompt, naming_steps.Prompts],
    run_dir: Path,
) -> tuple[dict[str, Mapping[str, Any]], naming_steps.ConfirmFigures | None]:
    """Confirm, quote and summarise the run's narratives; return the figures.

    `models` are the writer, System 1 and System 2, None when it is not built;
    `prompts` the summary's and naming's. Confirmation runs with
    `support.confirm` only; its figures come apart too, None without it.
    """
    writer, system_one, system_two = models
    prompt, naming_prompts = prompts
    stages: dict[str, Mapping[str, Any]] = {}
    confirmed = None
    if system_two is not None and cfg.support.confirm:
        confirmed = naming_stage.confirm(
            run_dir, texts, info, decider=system_two, support=cfg.support
        )
        stages["confirm"] = summary_report.stage_figures(
            confirmed, elapsed_s=confirmed.calls.elapsed_s
        )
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
    narratives_path = run_dir / evidence_report.NARRATIVES_FILE
    summary_report.write_narratives(
        evidence, [], source=narratives_path, dest=narratives_path
    )
    evidence_report.write_evidence(
        evidence, info, run_dir / evidence_report.EVIDENCE_FILE
    )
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
    summary_report.write_narratives(
        evidence, results, source=narratives_path, dest=narratives_path
    )
    summary_report.append_trace(trace, run_dir / summary_report.TRACE_FILE)
    stages["evidence"] = summary_report.stage_figures(
        evidence_figures, elapsed_s=evidence_figures.elapsed_s
    )
    stages["summary"] = summary_report.stage_figures(
        summary_figures, elapsed_s=summary_elapsed_s
    )
    return stages, confirmed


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


def _echo(
    stages: Mapping[str, Mapping[str, Any]],
    run_dir: Path,
    confirmed: naming_steps.ConfirmFigures | None,
) -> None:
    """Print each stage's outcome and what it cost; `confirmed` None: not run."""
    for stage in ("placement", "naming"):
        figures = stages[stage]
        if "reused_from" in figures:
            click.echo(f"{stage}: reused from {figures['reused_from']}")
        else:
            click.echo(f"{stage}: {figures['wall_s']:.0f} s")
    if stages["naming"].get("incomplete"):
        click.echo(
            f"{stages['naming']['incomplete']} selected narratives incomplete: their "
            "comparison with the rest of their topic did not fit support.max_decisions"
        )
    if stages["naming"].get("sampled"):
        click.echo(
            f"{stages['naming']['sampled']} selected narratives sampled: compared "
            "with only a sample of the rest of their topic "
            "(support.stage_b_sample_share)"
        )
    if confirmed is not None:
        click.echo(naming_steps.confirm_line(confirmed))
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

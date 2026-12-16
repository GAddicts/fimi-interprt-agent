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
    fimi-interprt-agent-interpret manifest=PATH chunk_naming.enabled=true
        embedder=openai_compatible embedder.model=MODEL embedder.revision=SHA
        decider@system_two=haiku ...
                      # names the manifest's chunk clusters instead of its clusters

Writes runs/RUN_NAME/ with the resolved config, its provenance, placements.parquet,
message_topics.parquet, narratives.parquet, assignments.parquet, evidence.parquet,
clusters.parquet, trace.jsonl and summary.json. With chunk_naming.enabled,
chunk_clusters.parquet, chunk_candidates.parquet, chunk_merge_pairs.parquet and
chunk_assignments.parquet stand for clusters.parquet.
"""

import logging
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import click
import hydra
import rootutils
import structlog
from attrs import frozen
from omegaconf import DictConfig

from nuikit import runs, seeding
from nuikit.errors import ConfigError, DataError, cli_boundary
from nuikit.logging import configure_logging

from fimi_interprt_agent import paths
from fimi_interprt_agent.config import InterpretConfig
from fimi_interprt_agent.pipeline.inputs.index import loading as index_loading
from fimi_interprt_agent.pipeline.inputs.index.search import ChunkIndex, MessageIndex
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
from fimi_interprt_agent.pipeline.models.embedders.base import (
    Embedder,
    EmbedderFactory,
    EmbedFailed,
)
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    Writer,
    WriteRefused,
    WriterFactory,
)
from fimi_interprt_agent.pipeline.steps.evidence import loop as evidence_loop
from fimi_interprt_agent.pipeline.steps.evidence import report as evidence_report
from fimi_interprt_agent.pipeline.steps.evidence import steps as evidence_steps
from fimi_interprt_agent.pipeline.steps.naming import chunk_report, chunk_stage
from fimi_interprt_agent.pipeline.steps.naming import report as naming_report
from fimi_interprt_agent.pipeline.steps.naming import stage as naming_stage
from fimi_interprt_agent.pipeline.steps.naming import steps as naming_steps
from fimi_interprt_agent.pipeline.steps.naming.chunks import ChunkInputs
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
    _check_earlier_runs(cfg, texts, placements_from)
    prompt = summary_report.read_prompt(paths.PROMPTS_DIR)
    prompts = naming_report.read_prompts(paths.PROMPTS_DIR)
    index, cluster_ids = _index(cfg, manifest)
    naming = _choose_naming(
        cfg, manifest, (index, cluster_ids), texts=texts, info=info, prompts=prompts
    )
    models = _Models(
        WriterFactory.from_config(cfg.writer),
        DeciderFactory.from_config(cfg.system_one),
        _system_two(cfg, placements_from, naming),
    )
    taxonomy = taxonomy_loading.load(cfg.taxonomy) if placements_from is None else None
    _check_models(
        models,
        prompt=prompt,
        text=next(iter(texts.values()), ""),
        settings=(cfg.summary, cfg.support.passage_chars),
    )
    naming.check()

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
            deciders=(models.system_one, models.system_two),
            run_dir=run_dir,
        )
    stages["naming"] = naming.name(models, run_dir)
    finished, confirmed = _interpret(
        cfg,
        texts,
        info,
        naming=naming,
        models=models,
        prompts=(prompt, prompts),
        run_dir=run_dir,
    )
    stages.update(finished)
    summary_report.write_run_summary(stages, run_dir)
    log.info("interpret_finished", run_dir=str(run_dir))
    _echo(stages, run_dir, confirmed, naming.lines(stages["naming"]))


@frozen
class _Models:
    """The writer, System 1 and System 2, None when nothing asks it."""

    writer: Writer[Any]
    system_one: Decider[Any]
    system_two: Decider[Any] | None


class _Naming(Protocol):
    """One way to get the run's narratives; `main` chooses it once."""

    @property
    def needs_system_two(self) -> bool:
        """Tell whether naming itself calls System 2."""
        ...

    def check(self) -> None:
        """Raise a user error before the run starts if naming cannot run."""
        ...

    def name(self, models: _Models, run_dir: Path) -> dict[str, Any]:
        """Write the narratives and assignments into `run_dir`; return the figures."""
        ...

    def confirm(
        self, models: _Models, run_dir: Path
    ) -> naming_steps.ConfirmFigures | None:
        """Have System 2 confirm the narratives' support; None when it does not."""
        ...

    def lines(self, figures: Mapping[str, Any]) -> list[str]:
        """Return what to print of naming's figures."""
        ...


def _choose_naming(
    cfg: InterpretConfig,
    manifest: Manifest,
    indexed: tuple[MessageIndex | None, list[str]],
    *,
    texts: Mapping[str, str],
    info: Mapping[str, MessageInfo],
    prompts: naming_steps.Prompts,
) -> _Naming:
    """Return how this run names: reused, by message or by chunk.

    `indexed` is the message index and the clusters to name, None and none with
    `narratives_dir`. Chunk naming reads its chunks, their texts and the titles
    here, before any call.
    """
    index, cluster_ids = indexed
    if cfg.narratives_dir is not None or index is None:
        return _ReusedNaming(cfg, texts, info)
    if cfg.chunk_naming.enabled:
        chunks = index_loading.load_chunks(manifest)
        return _ChunkNaming(
            cfg,
            manifest,
            chunks,
            chunk_texts=sampling_report.read_chunk_texts(manifest),
            titles=sampling_report.read_titles(manifest),
            texts=texts,
            info=info,
            embedder=EmbedderFactory.from_config(cfg.embedder),
            prompt=prompts.propose,
        )
    return _MessageNaming(
        cfg,
        index,
        cluster_ids,
        texts=texts,
        info=info,
        prompts=prompts,
        with_sources=manifest.messages.source_column is not None,
    )


def _confirm(
    cfg: InterpretConfig,
    texts: Mapping[str, str],
    info: Mapping[str, MessageInfo],
    *,
    models: _Models,
    run_dir: Path,
) -> naming_steps.ConfirmFigures | None:
    """Confirm a naming run's tables with `support.confirm`; None without it."""
    if models.system_two is None or not cfg.support.confirm:
        return None
    return naming_stage.confirm(
        run_dir, texts, info, decider=models.system_two, support=cfg.support
    )


@frozen
class _ReusedNaming:
    """Naming copied from `narratives_dir`, confirmed again with `support.confirm`."""

    cfg: InterpretConfig
    texts: Mapping[str, str]
    info: Mapping[str, MessageInfo]

    @property
    def needs_system_two(self) -> bool:
        return False

    def check(self) -> None:
        pass  # The copied tables were read before any call.

    def name(self, models: _Models, run_dir: Path) -> dict[str, Any]:
        source = self.cfg.narratives_dir or run_dir
        _copy(source, run_dir, _NAMING_TABLES)
        summary_report.copy_trace(
            source / summary_report.TRACE_FILE, run_dir / summary_report.TRACE_FILE
        )
        return {"reused_from": str(source)}

    def confirm(
        self, models: _Models, run_dir: Path
    ) -> naming_steps.ConfirmFigures | None:
        return _confirm(self.cfg, self.texts, self.info, models=models, run_dir=run_dir)

    def lines(self, figures: Mapping[str, Any]) -> list[str]:
        return [f"naming: reused from {figures['reused_from']}"]


@frozen
class _MessageNaming:
    """Naming the placed message clusters, as `name-clusters` does."""

    cfg: InterpretConfig
    index: MessageIndex
    cluster_ids: list[str]
    texts: Mapping[str, str]
    info: Mapping[str, MessageInfo]
    prompts: naming_steps.Prompts
    with_sources: bool

    @property
    def needs_system_two(self) -> bool:
        return False

    def check(self) -> None:
        pass  # The naming stage checks its estimate once placements exist.

    def name(self, models: _Models, run_dir: Path) -> dict[str, Any]:
        return _name(
            self.cfg,
            self.index,
            self.texts,
            self.info,
            self.cluster_ids,
            models=(models.writer, models.system_one),
            prompts=self.prompts,
            with_sources=self.with_sources,
            run_dir=run_dir,
        )

    def confirm(
        self, models: _Models, run_dir: Path
    ) -> naming_steps.ConfirmFigures | None:
        return _confirm(self.cfg, self.texts, self.info, models=models, run_dir=run_dir)

    def lines(self, figures: Mapping[str, Any]) -> list[str]:
        found = [f"naming: {figures['wall_s']:.0f} s"]
        if figures.get("incomplete"):
            found.append(
                f"{figures['incomplete']} selected narratives incomplete: their "
                "comparison with the rest of their topic did not fit "
                "support.max_decisions"
            )
        if figures.get("sampled"):
            found.append(
                f"{figures['sampled']} selected narratives sampled: compared with "
                "only a sample of the rest of their topic "
                "(support.stage_b_sample_share)"
            )
        return found


@frozen
class _ChunkNaming:
    """Naming the manifest's chunk clusters, which confirms its own counts."""

    cfg: InterpretConfig
    manifest: Manifest
    chunks: ChunkIndex
    chunk_texts: Mapping[str, str]
    titles: Mapping[str, str]
    texts: Mapping[str, str]
    info: Mapping[str, MessageInfo]
    embedder: Embedder[Any]
    prompt: naming_steps.Prompt

    @property
    def needs_system_two(self) -> bool:
        return True

    def check(self) -> None:
        _check_embedder(
            self.embedder, self.manifest, dim=self.chunks.index.vectors.shape[1]
        )

    def name(self, models: _Models, run_dir: Path) -> dict[str, Any]:
        """Name the chunk clusters of the placed messages; return the figures.

        Raises:
            ConfigError: The estimate of System 1 decisions or of System 2 calls
                is above its limit.
            DataError: No chunk cluster passes the naming rules.
        """
        if models.system_two is None:
            raise AssertionError("main builds System 2 for chunk naming")
        figures = chunk_stage.name_chunks(
            ChunkInputs(
                chunks=self.chunks,
                chunk_texts=self.chunk_texts,
                texts=self.texts,
                titles=self.titles,
                info=self.info,
                topics=chunk_report.read_topics(run_dir),
                with_sources=self.manifest.messages.source_column is not None,
            ),
            chunk_stage.ChunkModels(
                models.writer, self.embedder, models.system_one, models.system_two
            ),
            prompt=self.prompt,
            naming=self.cfg.naming,
            chunk_naming=self.cfg.chunk_naming,
            support=self.cfg.support,
            seed=self.cfg.seed,
            concurrency=self.cfg.concurrency,
            max_failed_share=self.cfg.max_failed_share,
            run_dir=run_dir,
        )
        return summary_report.stage_figures(figures, elapsed_s=figures.elapsed_s)

    def confirm(
        self, models: _Models, run_dir: Path
    ) -> naming_steps.ConfirmFigures | None:
        return None  # Chunk naming confirmed every count it made.

    def lines(self, figures: Mapping[str, Any]) -> list[str]:
        return [
            f"naming: {figures['wall_s']:.0f} s",
            f"chunk naming: {figures['clusters_named']} of {figures['clusters']} "
            f"chunk clusters named, {figures['candidates']} candidates merged into "
            f"{figures['narratives']} narratives in {figures['merge_rounds']} "
            f"rounds; {figures['statuses'].get('selected', 0)} selected, "
            f"{figures['tails_sampled']} with an estimated tail",
        ]


def _check_earlier_runs(
    cfg: InterpretConfig, texts: Mapping[str, str], placements_from: Path | None
) -> None:
    """Read the tables of the runs to copy, so a bad one fails before any call."""
    if cfg.narratives_dir is not None:
        evidence_report.read_narratives(cfg.narratives_dir)
        evidence_report.read_supporters(cfg.narratives_dir, texts)
    if placements_from is not None and cfg.narratives_dir is None:
        naming_report.read_placements(placements_from)


def _index(
    cfg: InterpretConfig, manifest: Manifest
) -> tuple[MessageIndex | None, list[str]]:
    """Return the message index and the clusters to place and name.

    None and no clusters with `narratives_dir`, which neither places nor names.

    Raises:
        DataError: No message belongs to a cluster.
    """
    if cfg.narratives_dir is not None:
        return None, []
    index = index_loading.load(manifest)
    cluster_ids = sorted(index.cluster_codes)[: cfg.limit_clusters]
    if not cluster_ids:
        raise DataError(
            f"no message of {cfg.manifest} belongs to a cluster; "
            "point manifest at a run whose messages table has cluster ids"
        )
    return index, cluster_ids


def _system_two(
    cfg: InterpretConfig, placements_from: Path | None, naming: _Naming
) -> Decider[Any] | None:
    """Return System 2 when placement, confirmation or naming asks it."""
    placing = cfg.placement.ask_system_two and placements_from is None
    if placing or cfg.support.confirm or naming.needs_system_two:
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
    naming: _Naming,
    models: _Models,
    prompts: tuple[naming_steps.Prompt, naming_steps.Prompts],
    run_dir: Path,
) -> tuple[dict[str, Mapping[str, Any]], naming_steps.ConfirmFigures | None]:
    """Confirm, quote and summarise the run's narratives; return the figures.

    `prompts` are the summary's and naming's. `naming` says whether System 2
    confirms; its figures come apart too, None when it does not.
    """
    writer, system_one = models.writer, models.system_one
    prompt, naming_prompts = prompts
    stages: dict[str, Mapping[str, Any]] = {}
    confirmed = naming.confirm(models, run_dir)
    if confirmed is not None:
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
    models: _Models,
    *,
    prompt: naming_steps.Prompt,
    text: str,
    settings: tuple[summary_steps.SummaryConfig, int],
) -> None:
    """Raise a user error unless the writer and each decider built answer once.

    `settings` are the summary's and the length of a passage.
    """
    summary, passage_chars = settings
    deciders = (models.system_one, models.system_two)
    try:
        models.writer.write(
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


def _check_embedder(embedder: Embedder[Any], manifest: Manifest, *, dim: int) -> None:
    """Raise a user error unless the embedder is the chunks' and answers once.

    Raises:
        ConfigError: Its model or revision is not the one the chunk embeddings
            name, it gives no vector, or a vector of another dimension than `dim`.
    """
    part = None if manifest.chunks is None else manifest.chunks.embeddings
    for key, found, expected in (
        ("model", embedder.model, None if part is None else part.model),
        ("revision", embedder.revision, None if part is None else part.revision),
    ):
        if found is not None and found != expected:
            raise ConfigError(
                f"embedder.{key} is {found} but the chunks were embedded with "
                f"{key} {expected}; set embedder.{key} to {expected}"
            )
    try:
        shape = embedder.embed(["a first check"]).shape
    except EmbedFailed as err:
        raise ConfigError(
            f"the embedder gave no vector for a first sentence: {err.reason}; check "
            "the embedder settings and its server"
        ) from err
    if shape != (1, dim):
        raise ConfigError(
            f"the embedder gives vectors of shape {shape}, the chunk embeddings "
            f"have {dim} dimensions; select the embedder of the chunks' model, or "
            f"set embedder.dim={dim} for the hashed one"
        )


def _echo(
    stages: Mapping[str, Mapping[str, Any]],
    run_dir: Path,
    confirmed: naming_steps.ConfirmFigures | None,
    naming: Sequence[str],
) -> None:
    """Print each stage's outcome and what it cost; `confirmed` None: not run.

    `naming` holds the lines the naming chosen prints.
    """
    placement = stages["placement"]
    if "reused_from" in placement:
        click.echo(f"placement: reused from {placement['reused_from']}")
    else:
        click.echo(f"placement: {placement['wall_s']:.0f} s")
    for line in naming:
        click.echo(line)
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

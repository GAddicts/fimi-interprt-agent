"""`fimi-interprt-agent-trace-posts`: find the posts that relate to each narrative.

Usage:

    fimi-interprt-agent-trace-posts run_dir=PATH decider@system_one=systemone
        system_one.model=MODEL embedder.base_url=URL run_name=trial    # one line

Reads the narratives of an interpreter run and the articles that state them, then
asks the store for the posts that link to one of those articles (route `link`)
and for the posts of the `trace.k` chunk vectors nearest each narrative's sentence,
which System 1 reads (route `semantic`). Writes runs/RUN_NAME/ with the resolved
config, its provenance, post_traces.parquet and summary.json.
"""

import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click
import hydra
import numpy as np
import rootutils
import structlog
from numpy.typing import NDArray
from omegaconf import DictConfig

from nuikit import runs, seeding
from nuikit.errors import ConfigError, DataError, cli_boundary
from nuikit.logging import configure_logging

from fimi_interprt_agent import paths
from fimi_interprt_agent.config import TracePostsConfig
from fimi_interprt_agent.pipeline.models.decisions import asking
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
from fimi_interprt_agent.pipeline.models.stores.base import (
    Store,
    StoreFactory,
    StoreFailed,
    VectorModel,
)
from fimi_interprt_agent.pipeline.steps.support import loop as support_loop
from fimi_interprt_agent.pipeline.steps.support import steps as support_steps
from fimi_interprt_agent.pipeline.steps.support.steps import Candidate
from fimi_interprt_agent.pipeline.steps.tracing import loop, report, steps
from fimi_interprt_agent.pipeline.steps.tracing.steps import TraceSummary

# Loads .env and sets PROJECT_ROOT for ${oc.env:...} in configs.
rootutils.setup_root(__file__, indicator=".project-root")

log = structlog.stdlib.get_logger()


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="trace_posts")
@cli_boundary
def main(dict_cfg: DictConfig) -> None:
    cfg = TracePostsConfig.from_hydra(dict_cfg)
    configure_logging(level=cfg.log_level, fmt=cfg.log_format)
    # The HTTP clients log every request; nuikit has no hook for third-party loggers.
    if cfg.log_level != "debug":
        for name in ("httpx", "httpx2"):
            logging.getLogger(name).setLevel(logging.WARNING)
    seeding.seed_everything(cfg.seed, deterministic=cfg.deterministic)
    candidates = report.read_narratives(cfg.run_dir, statuses=cfg.trace.statuses)
    if not candidates:
        raise DataError(
            f"no narrative of {cfg.run_dir} has a status in trace.statuses "
            f"({', '.join(cfg.trace.statuses)}); widen trace.statuses or point "
            "run_dir at another run"
        )
    supporting = report.read_supporting(cfg.run_dir, [c.id for c in candidates])
    support_steps.check_decisions(
        support_steps.estimate_decisions(len(candidates), cfg.trace.k),
        settings=cfg.support,
    )
    store = StoreFactory.from_config(cfg.store)
    embedder = EmbedderFactory.from_config(cfg.embedder)
    system_one = DeciderFactory.from_config(cfg.system_one)
    start_s = time.perf_counter()
    try:
        summary, run_dir = _trace(
            cfg,
            candidates,
            supporting,
            store=store,
            embedder=embedder,
            system_one=system_one,
        )
    except StoreFailed as err:
        raise ConfigError(
            f"a query of the store failed: {err.reason}; check the store settings, "
            "the server and the tunnel to it"
        ) from err
    finally:
        store.close()
    log.info(
        "trace_posts_finished",
        run_dir=str(run_dir),
        decisions=summary.decisions,
        elapsed_s=round(time.perf_counter() - start_s, 1),
    )
    _echo(summary)
    click.echo(f"results in {run_dir}")


def _trace(
    cfg: TracePostsConfig,
    candidates: Sequence[Candidate],
    supporting: dict[str, list[str]],
    *,
    store: Store[Any],
    embedder: Embedder[Any],
    system_one: Decider[Any],
) -> tuple[TraceSummary, Path]:
    """Run both routes, judge the near posts, write the tables.

    Returns the figures and the run folder.

    Raises:
        StoreFailed: A query of the store failed.
        ConfigError: The store, the embedder or System 1 does not work as set.
    """
    start_s = time.perf_counter()
    exclude = cfg.trace.platforms_exclude
    model = store.check()
    vectors = _embed(embedder, candidates, model=model)
    linked = loop.linked(supporting, store=store, platforms_exclude=exclude)
    nearest = loop.nearest(
        candidates, vectors, store=store, k=cfg.trace.k, platforms_exclude=exclude
    )
    near_ids = sorted({p.message_id for ps in nearest.values() for p in ps})
    texts = store.texts(near_ids) if near_ids else {}
    groups = steps.semantic_groups(candidates, nearest=nearest, texts=texts)
    estimate = steps.estimate_decisions(groups, texts, settings=cfg.support)
    support_steps.check_decisions(estimate, settings=cfg.support)
    if texts:
        first = next(iter(texts.values()))[: cfg.support.passage_chars]
        _check(system_one, text=first, sentence=candidates[0].sentence)

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    log.info(
        "judging_started",
        link_rows=len(linked.traces),
        near_posts=len(near_ids),
        decisions=estimate,
    )
    assignments = support_loop.assign_groups(
        groups,
        texts,
        decider=system_one,
        settings=cfg.support,
        concurrency=cfg.concurrency,
    )
    asking.check_failed(
        sum(a.failed for a in assignments),
        sum(a.decisions for a in assignments),
        phase="reading the posts near each narrative",
        max_share=cfg.max_failed_share,
    )
    traces = [*linked.traces, *steps.semantic_traces(nearest, assignments)]
    summary = steps.summarise(
        traces,
        assignments,
        narratives=len(candidates),
        articles=len(steps.articles_of(supporting)),
        articles_with_permalink=len(linked.permalinks),
        k=cfg.trace.k,
        elapsed_s=time.perf_counter() - start_s,
    )
    report.write_traces(traces, run_dir / report.TRACES_FILE)
    report.write_summary(summary, run_dir)
    return summary, run_dir


def _embed(
    embedder: Embedder[Any], candidates: Sequence[Candidate], *, model: VectorModel
) -> NDArray[np.float32]:
    """Return the vectors of the narratives' sentences, checked against the store's.

    Raises:
        ConfigError: The embedder's model is not the store's, it gave no usable
            vectors, or vectors of another dimension.
    """
    if embedder.model is not None and embedder.model != model.name:
        raise ConfigError(
            f"embedder.model is {embedder.model} but the store's vectors of "
            f"{model.model_id} come from {model.name}; set embedder.model to "
            f"{model.name}"
        )
    try:
        vectors = embedder.embed([c.sentence for c in candidates])
    except EmbedFailed as err:
        raise ConfigError(
            f"the embedder gave no vectors for the narratives: {err.reason}; check "
            "the embedder settings and its server"
        ) from err
    if vectors.shape != (len(candidates), model.dims):
        raise ConfigError(
            f"the embedder gave vectors of shape {vectors.shape} for "
            f"{len(candidates)} sentences, the store's have {model.dims} "
            "dimensions; select the embedder of the store's model"
        )
    return vectors


def _check(decider: Decider[Any], *, text: str, sentence: str) -> None:
    """Raise a user error unless System 1 answers a first question."""
    try:
        decider.decide_all(text, [states_question(sentence)])
    except DecisionFailed as err:
        raise ConfigError(
            f"the system_one decider gave no answer to a first question: "
            f"{err.reason}; check the system_one settings, its server or credentials"
        ) from err
    except DecisionRefused:
        pass  # A refusal of one question says nothing about the others.


def _echo(summary: TraceSummary) -> None:
    """Print what each route found."""
    link, near, stating = summary.link, summary.semantic, summary.semantic_states
    click.echo(
        f"{summary.narratives} narratives, {summary.articles} supporting articles "
        f"({summary.articles_with_permalink} with a permalink)"
    )
    click.echo(
        f"link: {link.posts} posts link to an article of {link.narratives} narratives"
    )
    click.echo(
        f"semantic: {near.posts} posts near a narrative, {stating.posts} of them "
        f"state one of {stating.narratives} narratives; {summary.decisions} System "
        f"1 decisions ({summary.decisions_unanswered} pairs unanswered), "
        f"{summary.elapsed_s:.0f} s"
    )

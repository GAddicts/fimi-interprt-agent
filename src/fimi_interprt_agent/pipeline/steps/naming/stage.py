"""The naming stage every command shares: form scopes, estimate, name, write."""

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import structlog
from attrs import asdict, evolve, frozen

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.index.search import MessageIndex
from fimi_interprt_agent.pipeline.models.decisions.base import Decider
from fimi_interprt_agent.pipeline.models.writers.base import Writer
from fimi_interprt_agent.pipeline.steps.naming import loop, report, steps
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    ClusterFigures,
    Estimate,
    NamingConfig,
    Placements,
    Prompts,
    Scope,
    ScopeCluster,
    ScopeResult,
    Summary,
)
from fimi_interprt_agent.pipeline.steps.sampling import families, sets
from fimi_interprt_agent.pipeline.steps.sampling.sets import SamplingConfig
from fimi_interprt_agent.pipeline.steps.support import steps as support_steps
from fimi_interprt_agent.pipeline.steps.support.steps import MessageInfo, SupportConfig

log = structlog.stdlib.get_logger()


@frozen
class Prepared:
    """The scopes to name, each cluster's generator and the decisions estimate.

    `generators` are the ones that drew the scopes; naming goes on drawing from
    them.
    """

    cluster_ids: tuple[str, ...]
    scopes: tuple[Scope, ...]
    generators: Mapping[str, np.random.Generator]
    estimate: Estimate


@frozen
class Named:
    """A naming stage's results, its clusters' figures and the run's figures."""

    results: tuple[ScopeResult, ...]
    clusters: tuple[ClusterFigures, ...]
    summary: Summary


def prepare(
    index: MessageIndex,
    texts: Mapping[str, str],
    cluster_ids: Sequence[str],
    *,
    placements: Placements | None,
    sampling: SamplingConfig,
    naming: NamingConfig,
    support: SupportConfig,
    seed: int,
) -> Prepared:
    """Return the scopes of `cluster_ids` with their neighbours and the estimate.

    With placements a topic's placed clusters form one scope, with its on-topic
    messages in no cluster; without, each cluster is its own scope.

    Raises:
        DataError: No cluster has a member to read.
        ConfigError: The estimate of System 1 decisions is above
            `support.max_decisions`.
    """
    generators = {cid: sets.cluster_rng(seed, cid) for cid in cluster_ids}
    by_scope: dict[str, list[ScopeCluster]] = {}
    for cid in cluster_ids:
        scope_id = steps.scope_of(cid, placements)
        if scope_id is None:
            continue
        drawn = sets.draw(index, texts, cid, settings=sampling, rng=generators[cid])
        found = families.group(
            index, texts, cid, duplicate_similarity=sampling.duplicate_similarity
        )
        units = steps.units_in_scope(
            cid,
            found,
            placements=placements,
            max_members=support.max_members_read,
            rng=generators[cid],
        )
        by_scope.setdefault(scope_id, []).append(
            ScopeCluster(cid, units, drawn.reading, len(search.members(index, cid)))
        )
    scopes = []
    for scope_id, clusters in sorted(by_scope.items()):
        nearest = steps.nearest_clusters(
            {c.cluster_id: search.centroid(index, c.cluster_id) for c in clusters},
            support.scope_neighbours,
        )
        scopes.append(
            Scope(
                scope_id,
                tuple(evolve(c, neighbours=nearest[c.cluster_id]) for c in clusters),
                () if placements is None else placements.unclustered.get(scope_id, ()),
            )
        )
    if not any(scope.units for scope in scopes):
        raise DataError(
            "no cluster named has a member to read; check placements_dir or raise "
            "limit_clusters"
        )
    counts = support_steps.passage_counts(
        [u for scope in scopes for u in (*scope.units, *scope.unclustered)],
        texts,
        settings=support,
    )
    estimates = [
        steps.estimate(scope, counts, naming=naming, support=support)
        for scope in scopes
    ]
    estimate = Estimate(
        stage_a=sum(e.stage_a for e in estimates),
        stage_b=sum(e.stage_b for e in estimates),
        unclustered=sum(e.unclustered for e in estimates),
    )
    steps.check_estimate(estimate, settings=support)
    return Prepared(tuple(cluster_ids), tuple(scopes), generators, estimate)


def name(
    prepared: Prepared,
    index: MessageIndex,
    texts: Mapping[str, str],
    info: Mapping[str, MessageInfo],
    *,
    writer: Writer[Any],
    decider: Decider[Any],
    prompts: Prompts,
    naming: NamingConfig,
    support: SupportConfig,
    with_sources: bool,
    concurrency: int,
    max_failed_share: float,
    run_dir: Path,
) -> Named:
    """Name every scope and write the tables into `run_dir`.

    Raises:
        DecisionsFailedError: More than `max_failed_share` of a stage's decisions
            failed; nothing is written.
    """
    start_s = time.perf_counter()
    estimate = prepared.estimate
    log.info(
        "naming_started",
        scopes=len(prepared.scopes),
        stage_a_at_most=estimate.stage_a,
        stage_b_at_most=estimate.stage_b,
        unclustered_at_most=estimate.unclustered,
    )
    results = []
    for scope in prepared.scopes:
        result = loop.name_scope(
            scope,
            texts,
            writer=writer,
            decider=decider,
            prompts=prompts,
            naming=naming,
            support=support,
            info=info,
            with_sources=with_sources,
            concurrency=concurrency,
            rngs=prepared.generators,
            max_failed_share=max_failed_share,
        )
        log.info(
            "scope_named",
            scope=scope.id,
            clusters=len(scope.clusters),
            families=len(scope.units),
            unclustered=len(scope.unclustered),
            candidates=len(result.candidates),
            decisions=asdict(result.decisions),
        )
        results.append(result)
    scoped = {c.cluster_id: r for r in results for c in r.scope.clusters}
    clusters = [
        steps.cluster_figures(cid, len(search.members(index, cid)), scoped.get(cid))
        for cid in prepared.cluster_ids
    ]
    summary = steps.summarise(
        results, clusters, elapsed_s=time.perf_counter() - start_s
    )
    report.write(results, clusters, summary, run_dir)
    return Named(tuple(results), tuple(clusters), summary)

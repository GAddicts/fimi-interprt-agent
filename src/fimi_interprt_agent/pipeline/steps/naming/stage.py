"""The naming stage every command shares: scopes, estimate, name, resume, confirm."""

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
    ConfirmFigures,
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
from fimi_interprt_agent.pipeline.steps.support import loop as support_loop
from fimi_interprt_agent.pipeline.steps.support import report as support_report
from fimi_interprt_agent.pipeline.steps.support import steps as support_steps
from fimi_interprt_agent.pipeline.steps.support.steps import (
    MessageInfo,
    Pair,
    SupportConfig,
)

log = structlog.stdlib.get_logger()


@frozen
class Prepared:
    """The scopes to name, each cluster's generator and the decisions estimate.

    `generators` are the ones that drew the scopes; naming goes on drawing from
    them. `estimates` and `fingerprints` hold each scope's, in the order of
    `scopes`. `resumed` holds the scopes whose checkpoint in `naming.resume_dir`
    is copied; `estimate` counts only the others.
    """

    cluster_ids: tuple[str, ...]
    scopes: tuple[Scope, ...]
    generators: Mapping[str, np.random.Generator]
    estimate: Estimate
    estimates: tuple[Estimate, ...] = ()
    fingerprints: tuple[Mapping[str, Any], ...] = ()
    resumed: frozenset[str] = frozenset()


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
    prompts: Prompts,
    writer_model: str,
    decider_model: str,
    seed: int,
) -> Prepared:
    """Return the scopes of `cluster_ids` with their neighbours and the estimate.

    With placements a topic's placed clusters form one scope, with its on-topic
    messages in no cluster; without, each cluster is its own scope. With
    `naming.resume_dir`, a scope whose checkpoint there has the fingerprint it
    has now is resumed, and the estimate leaves it out; `writer_model` and
    `decider_model` are the `steps.model_name`s the fingerprints hold.

    Raises:
        DataError: No cluster has a member to read, or `naming.resume_dir` is
            not a folder.
        ConfigError: The estimate of System 1 decisions for the scopes to name
            is above `support.max_decisions`.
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
    fingerprints = [
        steps.fingerprint(
            scope,
            naming=naming,
            support=support,
            prompts=prompts,
            writer_model=writer_model,
            decider_model=decider_model,
            seed=seed,
        )
        for scope in scopes
    ]
    resume = steps.Resume()
    if naming.resume_dir is not None:
        stored = report.read_fingerprints(naming.resume_dir, [s.id for s in scopes])
        resume = steps.plan_resume(
            {s.id: f for s, f in zip(scopes, fingerprints, strict=True)}, stored
        )
        for scope_id, keys in resume.stale.items():
            log.info("scope_checkpoint_stale", scope=scope_id, keys=list(keys))
    counts = support_steps.passage_counts(
        [
            u
            for scope in scopes
            if scope.id not in resume.resumed
            for u in (*scope.units, *scope.unclustered)
        ],
        texts,
        settings=support,
    )
    estimates = [
        Estimate(0, 0, 0)
        if scope.id in resume.resumed
        else steps.estimate(scope, counts, naming=naming, support=support)
        for scope in scopes
    ]
    estimate = steps.total(estimates)
    steps.check_estimate(estimate, settings=support)
    return Prepared(
        tuple(cluster_ids),
        tuple(scopes),
        generators,
        estimate,
        tuple(estimates),
        tuple(fingerprints),
        resume.resumed,
    )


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

    Each scope named is written to its checkpoint in `run_dir` as soon as it is
    done; a resumed one is read from `naming.resume_dir` and copied there. The
    tables are then written from all the scopes' results, in scope order. Each
    scope named may spend what is left of `support.max_decisions` after the
    scopes named before it, less stage A and the expected figures of those to
    name after it.

    Raises:
        DecisionsFailedError: More than `max_failed_share` of a stage's decisions
            failed; the scopes finished before stay in their checkpoints.
    """
    start_s = time.perf_counter()
    estimate = prepared.estimate
    log.info(
        "naming_started",
        scopes=len(prepared.scopes),
        resumed=len(prepared.resumed),
        stage_a_at_most=estimate.stage_a,
        stage_b_expected=estimate.stage_b_expected,
        stage_b_at_most=estimate.stage_b,
        unclustered_expected=estimate.unclustered_expected,
        unclustered_at_most=estimate.unclustered,
    )
    results: list[ScopeResult] = []
    spent = 0
    for position, scope in enumerate(prepared.scopes):
        if naming.resume_dir is not None and scope.id in prepared.resumed:
            stored = report.read_checkpoint(naming.resume_dir, scope.id)
            report.copy_checkpoint(naming.resume_dir, scope.id, run_dir=run_dir)
            log.info("scope_resumed", scope=scope.id, from_dir=str(naming.resume_dir))
            results.append(stored.result)
            continue
        later = prepared.estimates[position + 1 :]
        limit = support.max_decisions - spent - sum(e.expected for e in later)
        log.info(
            "scope_started",
            scope=scope.id,
            clusters=len(scope.clusters),
            families=len(scope.units),
            unclustered=len(scope.unclustered),
            candidates_at_most=steps.most_candidates(
                len(scope.clusters), naming=naming
            ),
            decisions_expected=prepared.estimates[position].expected,
        )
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
            max_decisions=max(limit, 0),
        )
        report.write_checkpoint(
            result,
            [
                steps.cluster_figures(c.cluster_id, c.members, result)
                for c in scope.clusters
            ],
            fingerprint=prepared.fingerprints[position],
            run_dir=run_dir,
        )
        log.info(
            "scope_named",
            scope=scope.id,
            clusters=len(scope.clusters),
            families=len(scope.units),
            unclustered=len(scope.unclustered),
            candidates=len(result.candidates),
            incomplete=len(result.incomplete),
            sampled=len(result.sampled),
            decisions=asdict(result.decisions),
        )
        spent += (
            result.decisions.stage_a
            + result.decisions.stage_b
            + result.decisions.unclustered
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


def confirm(
    run_dir: Path,
    texts: Mapping[str, str],
    info: Mapping[str, MessageInfo],
    *,
    decider: Decider[Any],
    support: SupportConfig,
) -> ConfirmFigures:
    """Have System 2 confirm the support of a naming run's tables in `run_dir`.

    Every supporting family of a narrative of `confirm_statuses` and
    `confirm_kinds` is asked about once, on the passage System 1's verdict
    stands on. The tables gain System 2's verdicts, each narrative's confirmed
    support and each cluster's coverage on it, and the narratives that fail
    `is_unconfirmed` go to review. Returns the stage's figures.

    Raises:
        ConfigError: There are more pairs than `max_confirm_calls`; no call is
            made and the tables stay as they are.
    """
    start_s = time.perf_counter()
    judged = report.read_judged(run_dir)
    assignments = run_dir / support_report.ASSIGNMENTS_FILE
    stated = support_report.read_stated(assignments)
    asked = {
        n.id: n
        for n in judged
        if n.status in support.confirm_statuses and n.kind in support.confirm_kinds
    }
    pairs = [
        Pair(narrative_id, asked[narrative_id].sentence, rep, passage)
        for (narrative_id, rep), passage in stated.passages.items()
        if narrative_id in asked
    ]
    support_steps.check_confirm_calls(len(pairs), settings=support)
    log.info("confirm_started", narratives=len(asked), pairs=len(pairs))
    confirmations = support_loop.confirm(
        pairs, texts, decider=decider, concurrency=support.confirm_concurrency
    )
    support_report.add_confirmation(assignments, confirmations)
    confirmed = support_steps.confirmed_figures(confirmations, stated.members)
    unconfirmed = {
        i
        for i, c in confirmed.items()
        if asked[i].status == "selected"
        and support_steps.is_unconfirmed(c, settings=support)
    }
    report.write_confirmed(run_dir, confirmed, unconfirmed=unconfirmed)
    judged = report.read_judged(run_dir)
    cover = steps.confirmed_cover(
        confirmations,
        {n.id for n in judged if n.status == "selected"},
        members=stated.members,
        cluster_of={m: i.cluster_id for m, i in info.items()},
    )
    families, read, messages, members = report.write_confirmed_cover(
        run_dir, cover, judged
    )
    figures = support_steps.summarise_confirm(
        confirmations,
        kinds={n.id: n.kind for n in judged},
        elapsed_s=time.perf_counter() - start_s,
    )
    log.info(
        "confirm_finished",
        pairs=figures.pairs,
        confirmed_share=figures.confirmed_share,
        unconfirmed=len(unconfirmed),
    )
    unclustered = cover.get(None)
    return ConfirmFigures(
        calls=figures,
        narratives_asked=len(asked),
        moved_to_review=len(unconfirmed),
        family_coverage_confirmed=families / read if read else None,
        message_coverage_confirmed=messages / members if members else None,
        unclustered_covered_confirmed=0
        if unclustered is None
        else unclustered.families,
    )

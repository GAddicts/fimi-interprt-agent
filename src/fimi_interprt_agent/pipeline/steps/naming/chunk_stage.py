"""Chunk naming in interpret: name chunk clusters, merge, count and confirm, write.

It runs after placement and hands evidence and summary a narratives table and an
assignments table of confirmed parent messages, as a naming run's.
"""

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import structlog
from attrs import frozen
from numpy.typing import NDArray

from nuikit.errors import ConfigError, DataError

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.models.decisions import asking
from fimi_interprt_agent.pipeline.models.decisions.base import Decider
from fimi_interprt_agent.pipeline.models.embedders.base import Embedder, EmbedFailed
from fimi_interprt_agent.pipeline.models.writers.base import Writer
from fimi_interprt_agent.pipeline.steps.naming import chunk_loop, chunk_report, chunks
from fimi_interprt_agent.pipeline.steps.naming.chunks import (
    ChunkCandidate,
    ChunkInputs,
    ChunkNamingConfig,
    Counted,
    Merged,
)
from fimi_interprt_agent.pipeline.steps.naming.steps import NamingConfig, Prompt
from fimi_interprt_agent.pipeline.steps.sampling import families, passages, sets
from fimi_interprt_agent.pipeline.steps.support import counting
from fimi_interprt_agent.pipeline.steps.support import loop as support_loop
from fimi_interprt_agent.pipeline.steps.support import steps as support_steps
from fimi_interprt_agent.pipeline.steps.support.counting import CountConfig, Shortlist
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Candidate,
    ConfirmSummary,
    SupportConfig,
)

log = structlog.stdlib.get_logger()


@frozen
class ChunkModels:
    """The writer that proposes, the embedder, System 1 and System 2."""

    writer: Writer[Any]
    embedder: Embedder[Any]
    system_one: Decider[Any]
    system_two: Decider[Any]


@frozen
class ChunkFigures:
    """What chunk naming found and cost.

    `merge_decisions`, `kind_decisions` and `count_decisions` are System 1's;
    `count_at_most` is the bound the guard checked. `not_located` counts the
    supporting parents whose best chunk was not found in the parent's text, so
    evidence reads their first passage.
    """

    clusters: int
    clusters_named: int
    writer_calls: int
    writer_failed: int
    writer_refused: int
    input_tokens: int
    output_tokens: int
    candidates: int
    narratives: int
    merge_rounds: int
    merge_pairs: int
    merge_pairs_asked: int
    merge_decisions: int
    kind_decisions: int
    count_at_most: int
    count_decisions: int
    tails_sampled: int
    confirm: ConfirmSummary
    statuses: Mapping[str, int]
    not_located: int
    elapsed_s: float


@frozen
class _Settings:
    """The settings chunk naming reads, and the run's limits."""

    naming: NamingConfig
    chunk_naming: ChunkNamingConfig
    support: SupportConfig
    seed: int
    concurrency: int
    max_failed_share: float


def name_chunks(
    inputs: ChunkInputs,
    models: ChunkModels,
    *,
    prompt: Prompt,
    naming: NamingConfig,
    chunk_naming: ChunkNamingConfig,
    support: SupportConfig,
    seed: int,
    concurrency: int,
    max_failed_share: float,
    run_dir: Path,
) -> ChunkFigures:
    """Name, merge, count and confirm the chunk clusters; write the tables.

    `naming` shapes the writer's request and what it shows, `chunk_naming` the
    rest; `support` holds the decisions guard, the confirmation limit and the
    status rule.

    Raises:
        DataError: No chunk cluster passes the naming rules, or the writer
            proposed nothing.
        ConfigError: The embedder gave no usable vectors, or counting may take
            more decisions than `support.max_decisions`, or confirming more
            calls than `support.max_confirm_calls`.
        DecisionsFailedError: More than `max_failed_share` of a phase's System 1
            decisions failed.
    """
    start_s = time.perf_counter()
    settings = _Settings(
        naming, chunk_naming, support, seed, concurrency, max_failed_share
    )
    index, parents = inputs.chunks.index, inputs.chunks.parents
    clusters = [
        chunks.describe(
            cid,
            search.members(index, cid),
            parents=parents,
            topics=inputs.topics,
            settings=chunk_naming,
        )
        for cid in sorted(index.cluster_codes)
    ]
    named = [c for c in clusters if c.named]
    if not named:
        raise DataError(
            f"none of {len(clusters)} chunk clusters passes the naming rules; lower "
            "chunk_naming.min_on_topic_share or chunk_naming.min_parents, or place "
            "more clusters"
        )
    shown = {
        c.cluster_id: chunks.pick_shown(
            chunks.order_by_centrality(index, c.cluster_id), parents, settings=naming
        )
        for c in named
    }
    log.info("chunk_naming_started", clusters=len(clusters), named=len(named))
    proposed = chunk_loop.propose(
        named,
        shown,
        {
            cid: [
                chunks.format_shown(
                    inputs.chunk_texts[k],
                    inputs.titles.get(parents[k], ""),
                    settings=naming,
                )
                for k in ids
            ]
            for cid, ids in shown.items()
        },
        writer=models.writer,
        prompt=prompt,
        settings=naming,
        concurrency=chunk_naming.writer_concurrency,
    )
    candidates = proposed.candidates
    if not candidates:
        raise DataError(
            f"the writer proposed no candidate for any of {len(named)} chunk "
            "clusters; check the writer settings and trace.jsonl"
        )
    log.info("chunk_clusters_named", candidates=len(candidates))
    vectors = _embed(
        models.embedder, [c.sentence for c in candidates], dim=index.vectors.shape[1]
    )
    by_id = {c.id: c for c in candidates}
    cluster_parents = {
        c.cluster_id: frozenset(parents[k] for k in search.members(index, c.cluster_id))
        for c in named
    }
    judge = chunk_loop.PairJudge(
        {c.id: c.sentence for c in candidates}, models.system_one, concurrency
    )
    merged = chunks.merge(
        [c.id for c in candidates],
        vectors=vectors,
        lists=[c.list for c in candidates],
        parents={c.id: cluster_parents[c.cluster_id] for c in candidates},
        judge=judge,
        settings=chunk_naming,
    )
    asking.check_failed(
        judge.failed,
        judge.decisions,
        phase="merging candidates",
        max_share=max_failed_share,
    )
    log.info("chunk_candidates_merged", narratives=len(merged.groups))
    kinds, kind_answers = chunk_loop.ask_kinds(
        {rep: by_id[rep].sentence for rep in merged.groups},
        decider=models.system_one,
        concurrency=concurrency,
    )
    asking.check_failed(
        asking.failed_count(kind_answers),
        len(kind_answers),
        phase="asking the kind of each narrative",
        max_share=max_failed_share,
    )
    row_of = {c.id: i for i, c in enumerate(candidates)}
    counted = _count(
        merged,
        by_id=by_id,
        vectors={rep: vectors[row_of[rep]] for rep in merged.groups},
        inputs=inputs,
        models=models,
        settings=settings,
        spent=judge.decisions + len(kind_answers),
    )
    assembled = chunks.assemble(
        merged,
        by_id=by_id,
        kinds=kinds,
        counted=counted,
        inputs=inputs,
        support=support,
    )
    chunk_report.write(
        clusters,
        candidates,
        group_of={m: rep for rep, group in merged.groups.items() for m in group},
        pairs=merged.pairs,
        reads=assembled.reads,
        run_dir=run_dir,
    )
    chunk_report.write_narratives(
        assembled.narratives,
        (assembled.assignments, assembled.confirmations),
        proposed.trace,
        in_cluster=assembled.in_cluster,
        run_dir=run_dir,
    )
    statuses: dict[str, int] = {}
    for n in assembled.narratives:
        statuses[n.judgement.status] = statuses.get(n.judgement.status, 0) + 1
    figures = ChunkFigures(
        clusters=len(clusters),
        clusters_named=len(named),
        writer_calls=len(proposed.trace),
        writer_failed=proposed.failed,
        writer_refused=proposed.refused,
        input_tokens=sum(r.input_tokens for r in proposed.trace),
        output_tokens=sum(r.output_tokens for r in proposed.trace),
        candidates=len(candidates),
        narratives=len(assembled.narratives),
        merge_rounds=merged.rounds,
        merge_pairs=len(merged.pairs),
        merge_pairs_asked=sum(p.asked for p in merged.pairs),
        merge_decisions=judge.decisions,
        kind_decisions=len(kind_answers),
        count_at_most=counted.at_most,
        count_decisions=counted.decisions,
        tails_sampled=len(counted.samples),
        confirm=support_steps.summarise_confirm(
            counted.confirmations,
            kinds={rep: k.kind for rep, k in kinds.items()},
            elapsed_s=counted.elapsed_s,
        ),
        statuses=statuses,
        not_located=assembled.not_located,
        elapsed_s=time.perf_counter() - start_s,
    )
    log.info(
        "chunk_naming_finished",
        narratives=len(assembled.narratives),
        selected=statuses.get("selected", 0),
        tails_sampled=figures.tails_sampled,
    )
    return figures


def _embed(
    embedder: Embedder[Any], sentences: Sequence[str], *, dim: int
) -> NDArray[np.float32]:
    """Return the sentences' vectors, checked against the chunks' dimension.

    Raises:
        ConfigError: The embedder gave no usable vectors, or vectors of another
            dimension than the chunks'.
    """
    try:
        vectors = embedder.embed(sentences)
    except EmbedFailed as err:
        raise ConfigError(
            f"the embedder gave no vectors for the candidates: {err.reason}; check "
            "the embedder settings and its server"
        ) from err
    if vectors.shape != (len(sentences), dim):
        raise ConfigError(
            f"the embedder gave vectors of shape {vectors.shape} for "
            f"{len(sentences)} sentences, the chunk embeddings have {dim} "
            "dimensions; select the embedder of the model the chunks were embedded "
            "with"
        )
    return vectors


def _count(
    merged: Merged,
    *,
    by_id: Mapping[str, ChunkCandidate],
    vectors: Mapping[str, NDArray[np.float32]],
    inputs: ChunkInputs,
    models: ChunkModels,
    settings: _Settings,
    spent: int,
) -> Counted:
    """Have System 1 read each narrative's exact set and sampled tail, System 2 confirm.

    `spent` counts the System 1 decisions made before counting, for the guard.
    """
    index, parents = inputs.chunks.index, inputs.chunks.parents
    counts, support = settings.chunk_naming, settings.support
    rep_of = {
        m: f.representative
        for f in families.group_texts(index.ids, inputs.chunk_texts)
        for m in f.members
    }
    pools = counting.topic_pools(index.ids, parents, inputs.topics)

    def listing(rep: str) -> Shortlist:
        group = merged.groups[rep]
        pool = counting.pool_of(pools, {by_id[m].topic for m in group})
        codes = [index.cluster_codes[by_id[m].cluster_id] for m in group]
        own = np.flatnonzero(np.isin(index.codes, codes)).tolist()
        # Scoring every chunk and keeping the pool's never copies its vectors.
        scores = (index.vectors @ vectors[rep])[pool]
        return counting.shortlist(pool, scores, own, settings=counts)

    narratives = [
        Candidate(rep, by_id[rep].sentence, by_id[rep].topic) for rep in merged.groups
    ]
    shortlists = {rep: listing(rep).slim() for rep in merged.groups}
    deepest = list(
        dict.fromkeys(
            (rep, rep_of[index.ids[row]])
            for rep, found in shortlists.items()
            for row in found.deepest
        )
    )
    split = {
        fam: len(
            passages.split(inputs.chunk_texts[fam], passage_chars=support.passage_chars)
        )
        for fam in {fam for _, fam in deepest}
    }
    exact_passages = sum(split[fam] for _, fam in deepest)
    at_most = counting.bound_decisions(exact_passages, len(narratives), settings=counts)
    counting.check_count(
        exact_passages, len(narratives), spent=spent, counts=counts, support=support
    )
    counting.check_confirm_bound(len(narratives), counts=counts, support=support)
    log.info(
        "chunk_count_started",
        narratives=len(narratives),
        exact_pairs_at_most=len(deepest),
        at_most=at_most,
    )
    read, verdicts = _read_steps(
        shortlists,
        rep_of=rep_of,
        narratives=narratives,
        inputs=inputs,
        models=models,
        settings=settings,
    )

    def stating(rep: str) -> set[int]:
        return _stating(
            rep,
            shortlists[rep],
            verdicts=verdicts,
            rep_of=rep_of,
            ids=index.ids,
            counts=counts,
        )

    samples: dict[str, list[tuple[int, int]]] = {}
    for rep, found in shortlists.items():
        if counting.samples_tail(found, stating(rep), settings=counts):
            samples[rep] = counting.draw_tail(
                listing(rep), settings=counts, rng=sets.cluster_rng(settings.seed, rep)
            )
    tail_pairs = list(
        dict.fromkeys(
            (rep, rep_of[index.ids[row]])
            for rep, drawn in samples.items()
            for row, _ in drawn
            if (rep, rep_of[index.ids[row]]) not in verdicts
        )
    )
    if tail_pairs:
        more = _read_pairs(
            tail_pairs,
            narratives,
            inputs=inputs,
            models=models,
            settings=settings,
            which="sampled",
        )
        read += more
        verdicts |= {(a.narrative_id, a.representative_id): a for a in more}
    to_confirm = _to_confirm(
        shortlists,
        samples,
        verdicts=verdicts,
        rep_of=rep_of,
        narratives=narratives,
        inputs=inputs,
        settings=settings,
    )
    support_steps.check_confirm_calls(len(to_confirm), settings=support)
    log.info("chunk_confirm_started", pairs=len(to_confirm), tails_sampled=len(samples))
    start_s = time.perf_counter()
    confirmations = support_loop.confirm(
        to_confirm,
        inputs.chunk_texts,
        decider=models.system_two,
        concurrency=support.confirm_concurrency,
    )
    by_pair = {(c.narrative_id, c.representative_id): c for c in confirmations}
    pairs = chunks.read_chunks(shortlists, samples, index.ids)
    confirmed: dict[tuple[str, str], bool | None] = {}
    for rep, chunk in pairs:
        found = by_pair.get((rep, rep_of[chunk]))
        confirmed[(rep, chunk)] = None if found is None else found.confirmed
    return Counted(
        verdicts={(rep, c): verdicts[(rep, rep_of[c])] for rep, c in pairs},
        asked={(rep, c): (rep, rep_of[c]) in by_pair for rep, c in pairs},
        confirmed=confirmed,
        shortlists=shortlists,
        samples=samples,
        confirmations=tuple(confirmations),
        at_most=at_most,
        decisions=sum(a.decisions for a in read),
        elapsed_s=time.perf_counter() - start_s,
    )


def _to_confirm(
    shortlists: Mapping[str, Shortlist],
    samples: Mapping[str, Sequence[tuple[int, int]]],
    *,
    verdicts: Mapping[tuple[str, str], support_steps.Assignment],
    rep_of: Mapping[str, str],
    narratives: Sequence[Candidate],
    inputs: ChunkInputs,
    settings: _Settings,
) -> list[support_steps.Pair]:
    """Return the pairs System 2 confirms: per narrative, a sample of its yes families.

    `counting.draw_confirmations` draws them from the families System 1 says
    state it, in the exact set and in the tail sample, with a generator of the
    seed and the narrative's id.
    """
    ids = inputs.chunks.index.ids
    sentences = {n.id: n.sentence for n in narratives}

    def yes(rep: str, rows: Sequence[int]) -> list[str]:
        families = dict.fromkeys(rep_of[ids[row]] for row in rows)
        return [f for f in families if verdicts[(rep, f)].supports]

    drawn: list[support_steps.Assignment] = []
    for rep, found in shortlists.items():
        exact = yes(rep, found.exact)
        in_exact = set(exact)
        tail = [
            f
            for f in yes(rep, [row for row, _ in samples.get(rep, ())])
            if f not in in_exact
        ]
        from_exact, from_tail = counting.draw_confirmations(
            exact,
            tail,
            settings=settings.chunk_naming,
            rng=sets.cluster_rng(settings.seed, f"{rep}/confirm"),
        )
        drawn += [verdicts[(rep, f)] for f in (*from_exact, *from_tail)]
    return support_steps.pairs_to_confirm(drawn, sentences)


def _stating(
    rep: str,
    found: Shortlist,
    *,
    verdicts: Mapping[tuple[str, str], support_steps.Assignment],
    rep_of: Mapping[str, str],
    ids: Sequence[str],
    counts: CountConfig,
) -> set[int]:
    """Return the rows of a narrative's window that System 1 says state it."""
    return {
        row
        for row in counting.window(found, settings=counts)
        if verdicts[(rep, rep_of[ids[row]])].supports
    }


def _read_steps(
    shortlists: dict[str, Shortlist],
    *,
    rep_of: Mapping[str, str],
    narratives: Sequence[Candidate],
    inputs: ChunkInputs,
    models: ChunkModels,
    settings: _Settings,
) -> tuple[
    list[support_steps.Assignment],
    dict[tuple[str, str], support_steps.Assignment],
]:
    """Read every narrative's exact chunks a step at a time; return System 1's verdicts.

    Each step is one batch over the narratives still going, so calls stay at
    full concurrency; a narrative goes on while `counting.continues` says so.
    `shortlists` are updated to the depth each narrative read.
    """
    ids, counts = inputs.chunks.index.ids, settings.chunk_naming
    read: list[support_steps.Assignment] = []
    verdicts: dict[tuple[str, str], support_steps.Assignment] = {}
    rows = {rep: found.exact for rep, found in shortlists.items()}
    step = 1
    while rows:
        pairs = list(
            dict.fromkeys(
                (rep, rep_of[ids[row]])
                for rep, found in rows.items()
                for row in found
                if (rep, rep_of[ids[row]]) not in verdicts
            )
        )
        log.info("chunk_count_step", step=step, narratives=len(rows), pairs=len(pairs))
        more = _read_pairs(
            pairs,
            narratives,
            inputs=inputs,
            models=models,
            settings=settings,
            which="exact",
        )
        read += more
        verdicts |= {(a.narrative_id, a.representative_id): a for a in more}
        going = [
            rep
            for rep in rows
            if counting.continues(
                shortlists[rep],
                _stating(
                    rep,
                    shortlists[rep],
                    verdicts=verdicts,
                    rep_of=rep_of,
                    ids=ids,
                    counts=counts,
                ),
                settings=counts,
            )
        ]
        rows = {}
        for rep in going:
            shortlists[rep], rows[rep] = counting.advance(
                shortlists[rep], settings=counts
            )
        step += 1
    return read, verdicts


def _read_pairs(
    pairs: Sequence[tuple[str, str]],
    narratives: Sequence[Candidate],
    *,
    inputs: ChunkInputs,
    models: ChunkModels,
    settings: _Settings,
    which: str,
) -> list[support_steps.Assignment]:
    """Have System 1 read `pairs`; stop the run when too many of its calls failed."""
    read = chunk_loop.read_pairs(
        pairs,
        narratives,
        inputs.chunk_texts,
        decider=models.system_one,
        settings=settings.support,
        concurrency=settings.concurrency,
    )
    asking.check_failed(
        sum(a.failed for a in read),
        sum(a.decisions for a in read),
        phase=f"counting the {which} chunks",
        max_share=settings.max_failed_share,
    )
    return read

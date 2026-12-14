"""Name one scope: propose candidates per cluster, assign the scope's texts, select."""

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from attrs import define, field

from fimi_interprt_agent.pipeline.models.decisions.base import Decider
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    Writer,
    WriteRefused,
    WriteRequest,
)
from fimi_interprt_agent.pipeline.steps.naming import steps
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    NamingConfig,
    Prompts,
    Proposal,
    Retry,
    RoundStatus,
    Scope,
    ScopeCluster,
    ScopeResult,
    TraceRecord,
)
from fimi_interprt_agent.pipeline.steps.support import loop as support_loop
from fimi_interprt_agent.pipeline.steps.support import steps as support_steps
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Assignment,
    Candidate,
    MessageInfo,
    SupportConfig,
)


def name_scope(
    scope: Scope,
    texts: Mapping[str, str],
    *,
    writer: Writer[Any],
    decider: Decider[Any],
    prompts: Prompts,
    naming: NamingConfig,
    support: SupportConfig,
    info: Mapping[str, MessageInfo],
    with_sources: bool,
    concurrency: int,
    rngs: Mapping[str, np.random.Generator],
) -> ScopeResult:
    """Return the candidates of a scope, their verdicts, judgements and figures.

    Every cluster proposes; every text of the scope is assigned to the new
    candidates; for up to `rounds` rounds in all, clusters with at least
    `min_uncovered` unsupported families propose again from those. `rngs` holds
    each cluster's own generator; `info` maps message ids to their metadata.
    """
    run = _Run(
        scope=scope,
        texts=texts,
        writer=writer,
        decider=decider,
        prompts=prompts,
        naming=naming,
        support=support,
        concurrency=concurrency,
    )
    for round_number in range(1, naming.rounds + 1):
        supported = run.supported()
        due = [
            c
            for c in scope.clusters
            if round_number == 1
            or steps.uncovered(c, supported) >= naming.min_uncovered
        ]
        new = [
            candidate
            for cluster in due
            for candidate in run.propose(
                cluster, round_number, supported, rngs[cluster.cluster_id]
            )
        ]
        if not new:
            continue
        run.assign(new)
    return run.result(info, with_sources=with_sources)


@define
class _Run:
    """State of naming one scope: candidates, verdicts, rounds and calls so far."""

    scope: Scope
    texts: Mapping[str, str]
    writer: Writer[Any]
    decider: Decider[Any]
    prompts: Prompts
    naming: NamingConfig
    support: SupportConfig
    concurrency: int
    candidates: list[Candidate] = field(factory=list)
    assignments: list[Assignment] = field(factory=list)
    proposals: list[Proposal] = field(factory=list)
    trace: list[TraceRecord] = field(factory=list)
    calls: dict[str, int] = field(factory=dict)
    assign_elapsed_s: float = 0.0

    def supported(self) -> frozenset[str]:
        return frozenset(a.representative_id for a in self.assignments if a.supports)

    def propose(
        self,
        cluster: ScopeCluster,
        round_number: int,
        supported: frozenset[str],
        rng: np.random.Generator,
    ) -> list[Candidate]:
        shown = steps.shown_texts(
            cluster,
            round_number=round_number,
            supported=supported,
            settings=self.naming,
            rng=rng,
        )
        if not steps.enough_shown(shown):
            return self._close(cluster, round_number, "too_few", [])
        request = steps.propose_request(
            self.prompts.propose,
            [steps.excerpt(self.texts[r], settings=self.naming) for r in shown],
            settings=self.naming,
        )
        try:
            claims = self._write_checked(cluster, round_number, request, shown)
        except _Ended as ended:
            return self._close(cluster, round_number, ended.status, [])
        candidates = [
            Candidate(
                id=f"{cluster.cluster_id}-r{round_number}-{n}",
                sentence=claim,
                scope=self.scope.id,
                cluster_id=cluster.cluster_id,
                round=round_number,
            )
            for n, claim in enumerate(claims, start=1)
        ]
        return self._close(cluster, round_number, "proposed", candidates)

    def _close(
        self,
        cluster: ScopeCluster,
        round_number: int,
        status: RoundStatus,
        candidates: list[Candidate],
    ) -> list[Candidate]:
        self.proposals.append(
            Proposal(
                cluster.cluster_id,
                round_number,
                status,
                tuple(c.id for c in candidates),
            )
        )
        self.candidates.extend(candidates)
        return candidates

    def _write_checked(
        self,
        cluster: ScopeCluster,
        round_number: int,
        request: WriteRequest,
        shown: Sequence[str],
    ) -> list[str]:
        """Return the claims written, asked again while off length or attributing.

        Length is asked up to `length_retries` times, attribution once after; the
        last claims are kept either way.
        """
        claims = self._write(cluster, round_number, request, shown, retry=None)
        for _ in range(self.naming.length_retries):
            again = steps.length_retry_request(request, claims, settings=self.naming)
            if again is None:
                break
            claims = self._write(cluster, round_number, again, shown, retry="length")
        again = steps.attribution_retry_request(
            request, claims, self.prompts.attribution
        )
        if again is not None:
            claims = self._write(
                cluster, round_number, again, shown, retry="attribution"
            )
        return claims

    def _write(
        self,
        cluster: ScopeCluster,
        round_number: int,
        request: WriteRequest,
        shown: Sequence[str],
        *,
        retry: Retry | None,
    ) -> list[str]:
        cid = cluster.cluster_id
        if self.calls.get(cid, 0) >= self.naming.max_calls_per_cluster:
            raise _Ended("budget")
        self.calls[cid] = self.calls.get(cid, 0) + 1
        start_s = time.perf_counter()
        written, claims, detail = None, [], ""
        status: RoundStatus = "proposed"
        try:
            written = self.writer.write(request)
            claims = steps.claims_of(written, settings=self.naming)
        except WriteRefused as err:
            status, detail = "refused", err.category
        except WriteFailed as err:
            status, detail = "failed", err.reason
        self.trace.append(
            TraceRecord(
                scope=self.scope.id,
                cluster_id=cid,
                round=round_number,
                prompt_version=self.prompts.propose.version,
                message_ids=tuple(shown),
                claims=tuple(claims),
                status="answered" if status == "proposed" else status,
                detail=detail,
                input_tokens=written.input_tokens if written else 0,
                output_tokens=written.output_tokens if written else 0,
                elapsed_s=time.perf_counter() - start_s,
                retry=retry,
            )
        )
        if status != "proposed":
            raise _Ended(status)
        return claims

    def assign(self, new: Sequence[Candidate]) -> None:
        start_s = time.perf_counter()
        self.assignments.extend(
            support_loop.assign(
                new,
                self.scope.units,
                self.texts,
                decider=self.decider,
                settings=self.support,
                concurrency=self.concurrency,
            )
        )
        self.assign_elapsed_s += time.perf_counter() - start_s

    def result(
        self, info: Mapping[str, MessageInfo], *, with_sources: bool
    ) -> ScopeResult:
        units = self.scope.units
        by_rep = {u.representative_id: u for u in units}
        ids = [c.id for c in self.candidates]
        support = support_steps.supporting(self.assignments)
        judgements = support_steps.judge(
            ids, support, families=len(units), settings=self.support
        )
        by_narrative: dict[str, list[Assignment]] = {i: [] for i in ids}
        for a in self.assignments:
            by_narrative[a.narrative_id].append(a)
        figures = {
            i: support_steps.figures(
                by_narrative[i],
                by_rep,
                info,
                families=len(units),
                with_sources=with_sources,
            )
            for i in ids
        }
        return ScopeResult(
            scope=self.scope,
            candidates=tuple(self.candidates),
            assignments=tuple(self.assignments),
            judgements=judgements,
            figures=figures,
            proposals=tuple(self.proposals),
            trace=tuple(self.trace),
            assign_elapsed_s=self.assign_elapsed_s,
        )


class _Ended(Exception):  # noqa: N818 - ends one cluster's round early with its status.
    """The cluster's round ends now with `status`."""

    def __init__(self, status: RoundStatus) -> None:
        super().__init__(status)
        self.status: RoundStatus = status

"""Name one scope: propose, compare with neighbourhoods, select, complete."""

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import structlog
from attrs import define, field

from fimi_interprt_agent.pipeline.models.decisions import asking
from fimi_interprt_agent.pipeline.models.decisions.base import Decider
from fimi_interprt_agent.pipeline.models.decisions.questions import kind_question
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    Writer,
    WriteRefused,
    WriteRequest,
)
from fimi_interprt_agent.pipeline.steps.naming import steps
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    KindAnswer,
    NamingConfig,
    Prompts,
    Proposal,
    Retry,
    RoundStatus,
    Scope,
    ScopeCluster,
    ScopeResult,
    Stage,
    StageDecisions,
    TraceRecord,
)
from fimi_interprt_agent.pipeline.steps.support import loop as support_loop
from fimi_interprt_agent.pipeline.steps.support import steps as support_steps
from fimi_interprt_agent.pipeline.steps.support.steps import (
    EXPLAINING,
    Assignment,
    Candidate,
    Judgement,
    Kind,
    MessageInfo,
    SupportConfig,
    Unit,
)

log = structlog.stdlib.get_logger()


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
    max_failed_share: float = 1.0,
    max_decisions: int | None = None,
) -> ScopeResult:
    """Return the candidates of a scope, their verdicts, judgements and figures.

    Stage A: every cluster proposes, and each new candidate is compared with the
    texts of its cluster's neighbourhood; for up to `rounds` rounds in all,
    clusters with at least `min_uncovered` families no candidate they were
    compared with supports propose again from those. The cover then picks from
    those supports. Stage B: each picked candidate is compared with the scope's
    texts it was not compared with yet (below `stage_b_sample_share` 1, first a
    sample drawn with its cluster's generator, and the rest only when the sample
    states it enough), and every candidate is judged, only the picked ones
    selectable. Last, the scope's texts in no cluster are compared with the
    selected candidates. `rngs` holds each cluster's own generator; `info` maps
    message ids to their metadata.

    `max_decisions` bounds the scope's comparisons: stage B and the texts in no
    cluster run within what stage A leaves of it, the picked candidates with the
    most stage A support first, and the rest stay incomplete; None: no bound.

    Raises:
        DecisionsFailedError: More than `max_failed_share` of a stage's
            decisions failed.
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
        rngs=rngs,
        max_decisions=max_decisions,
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
        run.ask_kinds(new)
        asking.check_failed(
            sum(a.status == "failed" for a in run.kind_answers[-len(new) :]),
            len(new),
            phase="judging the kinds of candidates",
            max_share=max_failed_share,
        )
        run.assign_near(new)
    run.check(
        "stage_a", "comparing candidates with their neighbourhoods", max_failed_share
    )
    picked = run.complete_picked()
    run.check(
        "stage_b", "comparing selected candidates with their topic", max_failed_share
    )
    judgements = run.judge(picked)
    run.read_unclustered(judgements)
    run.check("unclustered", "reading texts in no cluster", max_failed_share)
    return run.result(judgements, info, with_sources=with_sources)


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
    rngs: Mapping[str, np.random.Generator]
    max_decisions: int | None = None
    candidates: list[Candidate] = field(factory=list)
    assignments: list[Assignment] = field(factory=list)
    proposals: list[Proposal] = field(factory=list)
    trace: list[TraceRecord] = field(factory=list)
    calls: dict[str, int] = field(factory=dict)
    assign_elapsed_s: float = 0.0
    stages: dict[Stage, list[Assignment]] = field(
        factory=lambda: {"stage_a": [], "stage_b": [], "unclustered": []}
    )
    kinds: dict[str, KindAnswer] = field(factory=dict)
    kind_answers: list[asking.Answer] = field(factory=list)
    incomplete: set[str] = field(factory=set)
    sampled: set[str] = field(factory=set)

    def supported(self) -> frozenset[str]:
        """Return the texts a candidate of an explaining kind is supported by."""
        return frozenset(
            a.representative_id
            for a in self.assignments
            if a.supports and self.kinds[a.narrative_id].kind in EXPLAINING
        )

    def ask_kinds(self, new: Sequence[Candidate]) -> None:
        """Ask System 1 the kind of each new candidate, its sentence as the text."""
        question = kind_question()
        answers = asking.ask_all(
            self.decider,
            [(c.sentence, question) for c in new],
            concurrency=self.concurrency,
        )
        self.kind_answers.extend(answers)
        for candidate, answer in zip(new, answers, strict=True):
            decision = answer.decision
            self.kinds[candidate.id] = steps.kind_of(
                None if decision is None else decision.probabilities
            )

    def kind_map(self) -> dict[str, Kind]:
        return {c.id: self.kinds[c.id].kind for c in self.candidates}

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

    def assign_near(self, new: Sequence[Candidate]) -> None:
        """Compare each new candidate with its cluster's neighbourhood (stage A)."""
        by_cluster: dict[str, list[Candidate]] = {}
        for candidate in new:
            by_cluster.setdefault(str(candidate.cluster_id), []).append(candidate)
        self._assign(
            "stage_a",
            [
                (candidates, self.scope.neighbourhood(cid))
                for cid, candidates in by_cluster.items()
            ],
        )

    def complete_picked(self) -> list[str]:
        """Return the cover's picks, each compared with the texts it lacks (stage B).

        Within the budget, largest stage A support first; see `name_scope`.
        """
        ids = [c.id for c in self.candidates]
        support = support_steps.supporting(self.assignments)
        picked = support_steps.select_by_kind(
            ids,
            support,
            kinds=self.kind_map(),
            families=len(self.scope.units),
            settings=self.support,
        )
        asked: dict[str, set[str]] = {i: set() for i in picked}
        for a in self.assignments:
            if a.narrative_id in asked:
                asked[a.narrative_id].add(a.representative_id)
        by_id = {c.id: c for c in self.candidates}
        first: dict[str, list[Unit]] = {}
        rest: dict[str, list[Unit]] = {}
        for i in picked:
            lacking = [
                u for u in self.scope.units if u.representative_id not in asked[i]
            ]
            first[i], rest[i] = steps.split_sample(
                lacking, settings=self.support, rng=self.rngs[str(by_id[i].cluster_id)]
            )
        chosen = self._within_budget(
            sorted(picked, key=lambda i: -len(support.get(i, frozenset()))),
            {i: self._cost(units) for i, units in first.items()},
        )
        lacking = [(by_id[i], first[i]) for i in picked if i in chosen]
        kinds = self.kind_map()
        log.info(
            "scope_picked",
            scope=self.scope.id,
            candidates=len(ids),
            picked=dict(sorted(Counter(kinds[i] for i in picked).items())),
            stage_b_decisions=sum(
                sum(
                    support_steps.passage_counts(
                        units, self.texts, settings=self.support
                    ).values()
                )
                for _, units in lacking
            ),
        )
        self._ask_by_text(lacking)
        if self.support.samples_first:
            self._ask_rest(picked, chosen, rest)
        return picked

    def _ask_rest(
        self,
        picked: Sequence[str],
        chosen: set[str],
        rest: Mapping[str, Sequence[Unit]],
    ) -> None:
        """Compare the picks whose sample stated them enough with their rest.

        The others asked about their sample are marked sampled; within the
        budget, the most supported so far first, the rest stay incomplete.
        """
        sample = list(self.stages["stage_b"])
        rest = {i: units for i, units in rest.items() if i in chosen}
        going = steps.find_going_on(rest, sample, settings=self.support)
        self.sampled |= {i for i, units in rest.items() if units} - set(going)
        support = support_steps.supporting(self.assignments)
        taken = self._within_budget(
            sorted(going, key=lambda i: -len(support.get(i, frozenset()))),
            {i: self._cost(rest[i]) for i in going},
        )
        by_id = {c.id: c for c in self.candidates}
        self._ask_by_text([(by_id[i], rest[i]) for i in going if i in taken])
        log.info(
            "stage_b_sampled",
            scope=self.scope.id,
            picked=len(picked),
            sampled_only=len(self.sampled),
            sample_pairs=len(sample),
            rest_pairs=len(self.stages["stage_b"]) - len(sample),
        )

    def _cost(self, units: Sequence[Unit]) -> int:
        if self.max_decisions is None:
            return 0
        counts = support_steps.passage_counts(units, self.texts, settings=self.support)
        return sum(counts.values())

    def _within_budget(
        self, ordered: Sequence[str], costs: Mapping[str, int]
    ) -> set[str]:
        """Return the candidates of `ordered` that fit what is left, in order.

        The first that does not fit ends the run of those taken, but costless
        ones are still taken; the others are marked incomplete.
        """
        if self.max_decisions is None:
            return set(ordered)
        spent = sum(self._decisions(s) for s in ("stage_a", "stage_b", "unclustered"))
        left = self.max_decisions - spent
        taken: set[str] = set()
        full = False
        for i in ordered:
            if costs[i] == 0 or (not full and costs[i] <= left):
                taken.add(i)
                left -= costs[i]
            else:
                full = True
                self.incomplete.add(i)
        return taken

    def judge(self, picked: Sequence[str]) -> dict[str, Judgement]:
        return support_steps.judge_by_kind(
            [c.id for c in self.candidates],
            support_steps.supporting(self.assignments),
            kinds=self.kind_map(),
            families=len(self.scope.units),
            settings=self.support,
            selectable=set(picked),
        )

    def read_unclustered(self, judgements: Mapping[str, Judgement]) -> None:
        """Compare the scope's texts in no cluster with its selected candidates.

        Within the budget, largest support first; see `name_scope`.
        """
        selected = [c for c in self.candidates if judgements[c.id].status == "selected"]
        if not (selected and self.scope.unclustered):
            return
        support = support_steps.supporting(self.assignments)
        cost = self._cost(self.scope.unclustered)
        chosen = self._within_budget(
            sorted(
                (c.id for c in selected),
                key=lambda i: -len(support.get(i, frozenset())),
            ),
            dict.fromkeys((c.id for c in selected), cost),
        )
        kept = [c for c in selected if c.id in chosen]
        if kept:
            self._assign("unclustered", [(kept, self.scope.unclustered)])

    def _ask_by_text(self, lacking: Sequence[tuple[Candidate, Sequence[Unit]]]) -> None:
        """Compare each candidate with the units it lacks (stage B), text by text.

        Each passage is asked about every candidate that lacks its text; the
        verdicts are kept by candidate, then unit, as `lacking` lists them.
        """
        rank = {
            (candidate.id, unit.representative_id): n
            for n, (candidate, unit) in enumerate(
                (c, u) for c, units in lacking for u in units
            )
        }
        self._assign("stage_b", steps.text_groups(lacking), rank=rank)

    def _assign(
        self,
        stage: Stage,
        groups: Sequence[tuple[Sequence[Candidate], Sequence[Unit]]],
        *,
        rank: Mapping[tuple[str, str], int] | None = None,
    ) -> None:
        """Ask System 1 about `groups`; `rank`, if given, orders the verdicts."""
        start_s = time.perf_counter()
        found = support_loop.assign_groups(
            groups,
            self.texts,
            decider=self.decider,
            settings=self.support,
            concurrency=self.concurrency,
        )
        if rank is not None:
            found.sort(key=lambda a: rank[(a.narrative_id, a.representative_id)])
        self.assignments.extend(found)
        self.stages[stage].extend(found)
        self.assign_elapsed_s += time.perf_counter() - start_s

    def _decisions(self, stage: Stage) -> int:
        return sum(a.decisions for a in self.stages[stage])

    def check(self, stage: Stage, phase: str, max_share: float) -> None:
        found = self.stages[stage]
        asking.check_failed(
            sum(a.failed for a in found),
            sum(a.decisions for a in found),
            phase=phase,
            max_share=max_share,
        )

    def result(
        self,
        judgements: Mapping[str, Judgement],
        info: Mapping[str, MessageInfo],
        *,
        with_sources: bool,
    ) -> ScopeResult:
        units = self.scope.units
        by_rep = {u.representative_id: u for u in (*units, *self.scope.unclustered)}
        ids = [c.id for c in self.candidates]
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
            kinds={c.id: self.kinds[c.id] for c in self.candidates},
            decisions=StageDecisions(
                kinds=len(self.kind_answers),
                stage_a=self._decisions("stage_a"),
                stage_b=self._decisions("stage_b"),
                unclustered=self._decisions("unclustered"),
            ),
            incomplete=frozenset(self.incomplete),
            sampled=frozenset(self.sampled),
        )


class _Ended(Exception):  # noqa: N818 - ends one cluster's round early with its status.
    """The cluster's round ends now with `status`."""

    def __init__(self, status: RoundStatus) -> None:
        super().__init__(status)
        self.status: RoundStatus = status

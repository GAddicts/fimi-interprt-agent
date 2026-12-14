"""Name one cluster: write a sentence, test, revise and confirm it with a reader."""

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from attrs import define, field, frozen

from fimi_interprt_agent.pipeline.models.decisions import asking
from fimi_interprt_agent.pipeline.models.decisions.asking import Answer
from fimi_interprt_agent.pipeline.models.decisions.base import Decider
from fimi_interprt_agent.pipeline.models.decisions.questions import states_question
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    Writer,
    WriteRefused,
    WriteRequest,
)
from fimi_interprt_agent.pipeline.steps.naming import steps
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    ClusterResult,
    Estimate,
    NamingConfig,
    Outcome,
    Prompt,
    Prompts,
    Retry,
    Step,
    TraceRecord,
)
from fimi_interprt_agent.pipeline.steps.sampling.sets import SampleSets


def name_cluster(
    sets: SampleSets,
    texts: Mapping[str, str],
    *,
    writer: Writer[Any],
    reader: Decider[Any],
    prompts: Prompts,
    settings: NamingConfig,
    concurrency: int,
    rng: np.random.Generator,
) -> ClusterResult:
    """Return the outcome of naming the cluster of `sets`.

    `texts` maps every message id of the sets to its text; `concurrency` bounds the
    reader calls at once; `rng` is the cluster's own generator.
    """
    run = _Run(
        sets=sets,
        texts=texts,
        writer=writer,
        reader=reader,
        prompts=prompts,
        settings=settings,
        concurrency=concurrency,
    )
    if sets.status == "too_small":
        return run.result("too_small")
    try:
        return run.name(rng)
    except _Stop as stop:
        return run.result(stop.outcome)


class _Stop(Exception):  # noqa: N818 - ends one cluster's run early with its outcome.
    """The cluster ends now with `outcome`."""

    def __init__(self, outcome: Outcome) -> None:
        super().__init__(outcome)
        self.outcome: Outcome = outcome


@frozen
class _Candidate:
    """A sentence tested on the revise and far sets."""

    narrative: str
    revise: tuple[Answer, ...]
    far: tuple[Answer, ...]
    coverage: Estimate
    specificity: Estimate


@define
class _Run:
    """State of naming one cluster: what was written and asked, and what is kept."""

    sets: SampleSets
    texts: Mapping[str, str]
    writer: Writer[Any]
    reader: Decider[Any]
    prompts: Prompts
    settings: NamingConfig
    concurrency: int
    trace: list[TraceRecord] = field(factory=list)
    written: int = 0
    revisions: int = 0
    narrative: str | None = None
    specificity: Estimate | None = None
    coverage: Estimate | None = None
    disputes: float | None = None
    second: str | None = None

    def name(self, rng: np.random.Generator) -> ClusterResult:
        reading = self.sets.reading
        first = self._write_checked(
            "name",
            steps.name_request(self.prompts.name, self._texts(reading)),
            self.prompts.name,
            reading,
        )
        self.narrative = first
        chosen, revise_answers = first, ()
        if self.sets.status == "sampled":
            kept = self._test_and_revise(first, rng)
            chosen, revise_answers = kept.narrative, kept.revise
            confirm = self._read("confirm", chosen, self.sets.confirm)
        else:
            ids = (*self.sets.confirm, *self.sets.far)
            answers = self._read("confirm", first, ids)
            confirm = answers[: len(self.sets.confirm)]
            self.specificity = steps.specificity(answers[len(self.sets.confirm) :])
        self.coverage = steps.coverage(confirm)
        self.disputes = steps.dispute_share(confirm)
        passed = steps.confirmed(self.coverage, settings=self.settings)
        if not steps.second_claim_due(
            passed=passed, disputes=self.disputes, settings=self.settings
        ):
            return self.result("confirmed")
        rejected = _not_accepted(self.sets.revise, revise_answers) + _not_accepted(
            self.sets.confirm, confirm
        )
        outcome = self._second_claim(chosen, sorted(rejected), passed=passed, rng=rng)
        return self.result(outcome)

    def _test_and_revise(self, first: str, rng: np.random.Generator) -> _Candidate:
        candidates = [self._test(first)]
        self._keep(candidates)
        while (
            not steps.passes(
                candidates[-1].coverage,
                candidates[-1].specificity,
                settings=self.settings,
            )
            and self.revisions < self.settings.max_revisions
        ):
            last = candidates[-1]
            rejected = _not_accepted(self.sets.revise, last.revise)
            accepted = [
                message_id
                for message_id, answer in zip(self.sets.far, last.far, strict=True)
                if answer.decision is not None and answer.decision.answer == "states"
            ]
            if not rejected and not accepted:
                break
            rejected = steps.capped(
                rejected, cap=self.settings.max_revise_members, rng=rng
            )
            accepted = steps.capped(
                accepted, cap=self.settings.max_revise_outside, rng=rng
            )
            request = steps.revise_request(
                self.prompts.revise,
                last.narrative,
                covered=last.coverage,
                specific=last.specificity,
                settings=self.settings,
                rejected=self._texts(rejected),
                accepted=self._texts(accepted),
            )
            revised = self._write_checked(
                "revise", request, self.prompts.revise, (*rejected, *accepted)
            )
            self.revisions += 1
            candidates.append(self._test(revised))
            self._keep(candidates)
        return candidates[self._keep(candidates)]

    def _keep(self, candidates: Sequence[_Candidate]) -> int:
        index = steps.best(
            [(c.coverage, c.specificity) for c in candidates], settings=self.settings
        )
        self.narrative = candidates[index].narrative
        self.specificity = candidates[index].specificity
        return index

    def _test(self, narrative: str) -> _Candidate:
        answers = self._read("test", narrative, (*self.sets.revise, *self.sets.far))
        revise = tuple(answers[: len(self.sets.revise)])
        far = tuple(answers[len(self.sets.revise) :])
        return _Candidate(
            narrative=narrative,
            revise=revise,
            far=far,
            coverage=steps.coverage(revise),
            specificity=steps.specificity(far),
        )

    def _second_claim(
        self,
        narrative: str,
        rejected: Sequence[str],
        *,
        passed: bool,
        rng: np.random.Generator,
    ) -> Outcome:
        fallback: Outcome = "confirmed" if passed else "low_coverage"
        order: list[int] = rng.permutation(len(rejected)).tolist()
        shuffled = [rejected[i] for i in order]
        naming, testing = shuffled[: len(shuffled) // 2], shuffled[len(shuffled) // 2 :]
        if len(testing) < self.settings.second_claim_min:
            return fallback
        request = steps.second_claim_request(
            self.prompts.second_claim, narrative, self._texts(naming)
        )
        second = self._write_checked(
            "second_claim", request, self.prompts.second_claim, naming
        )
        covered = steps.coverage(self._read("second_test", second, testing))
        if (
            covered.share is not None
            and covered.share >= self.settings.second_claim_coverage
        ):
            self.second = second
            return "two_claims"
        return fallback

    def _write_checked(
        self,
        step: Step,
        request: WriteRequest,
        prompt: Prompt,
        message_ids: Sequence[str],
    ) -> str:
        """Return a written sentence, asked again while off length or attributing.

        Length is asked up to `length_retries` times, attribution once after; the
        last sentence is kept either way.
        """
        narrative = self._write(step, request, prompt, message_ids)
        for _ in range(self.settings.length_retries):
            words = steps.count_words(narrative)
            if steps.length_ok(words, settings=self.settings):
                break
            again = steps.length_retry_request(
                request, narrative, words=words, settings=self.settings
            )
            narrative = self._write(step, again, prompt, message_ids, retry="length")
        match = steps.attribution(narrative, self.prompts.attribution)
        if match is not None:
            again = steps.attribution_retry_request(request, narrative, match)
            narrative = self._write(
                step, again, prompt, message_ids, retry="attribution"
            )
        return narrative

    def _write(
        self,
        step: Step,
        request: WriteRequest,
        prompt: Prompt,
        message_ids: Sequence[str],
        *,
        retry: Retry | None = None,
    ) -> str:
        self._budget(1)
        self.written += 1
        start = time.perf_counter()
        written, narrative, status, detail = None, "", "answered", ""
        try:
            written = self.writer.write(request)
            narrative = steps.narrative_of(written)
        except WriteRefused as err:
            status, detail = "refused", err.category
        except WriteFailed as err:
            status, detail = "failed", err.reason
        self.trace.append(
            TraceRecord(
                step=step,
                cluster_id=self.sets.cluster_id,
                candidate=self.written,
                prompt_version=prompt.version,
                message_ids=tuple(message_ids),
                narrative=narrative,
                answer="",
                probabilities={},
                status=status,
                detail=detail,
                input_tokens=written.input_tokens if written else 0,
                output_tokens=written.output_tokens if written else 0,
                elapsed_s=time.perf_counter() - start,
                retry=retry,
            )
        )
        if status != "answered":
            raise _Stop("refused")
        return narrative

    def _read(
        self, step: Step, narrative: str, message_ids: Sequence[str]
    ) -> list[Answer]:
        self._budget(len(message_ids))
        question = states_question(narrative)
        answers = asking.ask_all(
            self.reader,
            [(self.texts[message_id], question) for message_id in message_ids],
            concurrency=self.concurrency,
        )
        for message_id, answer in zip(message_ids, answers, strict=True):
            decision = answer.decision
            self.trace.append(
                TraceRecord(
                    step=step,
                    cluster_id=self.sets.cluster_id,
                    candidate=self.written,
                    prompt_version="",
                    message_ids=(message_id,),
                    narrative=narrative,
                    answer=decision.answer if decision else "",
                    probabilities=decision.probabilities if decision else {},
                    status=answer.status,
                    detail=answer.detail,
                    input_tokens=decision.input_tokens if decision else 0,
                    output_tokens=decision.output_tokens if decision else 0,
                    elapsed_s=answer.elapsed_s,
                )
            )
        return answers

    def _budget(self, calls: int) -> None:
        if len(self.trace) + calls > self.settings.max_calls_per_cluster:
            raise _Stop("budget")

    def _texts(self, message_ids: Sequence[str]) -> list[str]:
        return [self.texts[message_id] for message_id in message_ids]

    def result(self, outcome: Outcome) -> ClusterResult:
        kept = [s for s in (self.narrative, self.second) if s is not None]
        check = (
            steps.check_sentences(
                kept, phrases=self.prompts.attribution, settings=self.settings
            )
            if kept
            else None
        )
        return ClusterResult(
            cluster_id=self.sets.cluster_id,
            sampling_status=self.sets.status,
            outcome=outcome,
            narrative=self.narrative,
            second_narrative=self.second,
            coverage=self.coverage,
            specificity=self.specificity,
            dispute_share=self.disputes,
            revisions=self.revisions,
            check=check,
            trace=tuple(self.trace),
        )


def _not_accepted(message_ids: Sequence[str], answers: Sequence[Answer]) -> list[str]:
    """Return the ids whose answered verdict is not `states`."""
    return [
        message_id
        for message_id, answer in zip(message_ids, answers, strict=True)
        if answer.decision is not None and answer.decision.answer != "states"
    ]

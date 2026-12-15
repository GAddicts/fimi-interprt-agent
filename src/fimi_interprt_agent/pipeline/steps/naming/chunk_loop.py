"""The calls of chunk naming: the writer proposes, System 1 judges, reads and counts."""

import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from attrs import define, field, frozen

from fimi_interprt_agent.pipeline.models.decisions import asking
from fimi_interprt_agent.pipeline.models.decisions.asking import Answer
from fimi_interprt_agent.pipeline.models.decisions.base import Decider
from fimi_interprt_agent.pipeline.models.decisions.questions import (
    kind_question,
    states_question,
)
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    Writer,
    WriteRefused,
)
from fimi_interprt_agent.pipeline.steps.naming import chunks, steps
from fimi_interprt_agent.pipeline.steps.naming.chunks import (
    Both,
    ChunkCandidate,
    ChunkCluster,
)
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    KindAnswer,
    NamingConfig,
    Prompt,
    TraceRecord,
)
from fimi_interprt_agent.pipeline.steps.support import loop as support_loop
from fimi_interprt_agent.pipeline.steps.support import steps as support_steps
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Assignment,
    Candidate,
    SupportConfig,
)


@frozen
class Proposed:
    """The candidates the writer proposed for the named clusters, and its calls.

    `failed` and `refused` count the clusters whose call got no claims.
    """

    candidates: tuple[ChunkCandidate, ...]
    trace: tuple[TraceRecord, ...]
    failed: int
    refused: int


def propose(
    clusters: Sequence[ChunkCluster],
    shown: Mapping[str, Sequence[str]],
    shown_texts: Mapping[str, Sequence[str]],
    *,
    writer: Writer[Any],
    prompt: Prompt,
    settings: NamingConfig,
    concurrency: int,
) -> Proposed:
    """Ask the writer once per cluster for its claims, `concurrency` calls at once.

    `shown` maps each cluster to the chunk ids shown, `shown_texts` to their
    texts as shown; the trace records the ids, never the texts.
    """

    def one(cluster: ChunkCluster) -> tuple[list[ChunkCandidate], TraceRecord]:
        request = steps.propose_request(
            prompt, shown_texts[cluster.cluster_id], settings=settings
        )
        start_s = time.perf_counter()
        written, found, status, detail = None, [], "answered", ""
        try:
            written = writer.write(request)
            found = chunks.parse_candidates(cluster, written, settings=settings)
        except WriteRefused as err:
            status, detail = "refused", err.category
        except WriteFailed as err:
            status, detail = "failed", err.reason
        record = TraceRecord(
            scope=cluster.topic or "",
            cluster_id=cluster.cluster_id,
            round=1,
            prompt_version=prompt.version,
            message_ids=tuple(shown[cluster.cluster_id]),
            claims=tuple(c.sentence for c in found),
            status=status,
            detail=detail,
            input_tokens=written.input_tokens if written else 0,
            output_tokens=written.output_tokens if written else 0,
            elapsed_s=time.perf_counter() - start_s,
        )
        return found, record

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        done = list(pool.map(one, clusters))
    return Proposed(
        candidates=tuple(c for found, _ in done for c in found),
        trace=tuple(record for _, record in done),
        failed=sum(record.status == "failed" for _, record in done),
        refused=sum(record.status == "refused" for _, record in done),
    )


@define
class PairJudge:
    """System 1 as the merge's judge: each sentence read as a text about the other.

    Called with pairs of candidate ids, it asks the standard `states` question
    both ways and returns both probabilities of `states`, None for a pair whose
    either call got no answer. It counts its decisions and failures.
    """

    sentences: Mapping[str, str]
    decider: Decider[Any]
    concurrency: int
    decisions: int = field(init=False, default=0)
    failed: int = field(init=False, default=0)
    _lock: threading.Lock = field(init=False, factory=threading.Lock)

    def __call__(self, pairs: Sequence[tuple[str, str]]) -> list[Both | None]:
        asked = [
            (self.sentences[a], states_question(self.sentences[b])) for a, b in pairs
        ] + [(self.sentences[b], states_question(self.sentences[a])) for a, b in pairs]
        answers = asking.ask_all(self.decider, asked, concurrency=self.concurrency)
        with self._lock:
            self.decisions += len(answers)
            self.failed += asking.failed_count(answers)
        return [
            _both(ab, ba)
            for ab, ba in zip(answers[: len(pairs)], answers[len(pairs) :], strict=True)
        ]


def _both(ab: Answer, ba: Answer) -> Both | None:
    if ab.decision is None or ba.decision is None:
        return None
    return (ab.decision.probabilities["states"], ba.decision.probabilities["states"])


def ask_kinds(
    sentences: Mapping[str, str], *, decider: Decider[Any], concurrency: int
) -> tuple[dict[str, KindAnswer], list[Answer]]:
    """Return System 1's kind of each sentence by id, and its answers."""
    question = kind_question()
    ids = list(sentences)
    answers = asking.ask_all(
        decider, [(sentences[i], question) for i in ids], concurrency=concurrency
    )
    kinds = {
        i: steps.kind_of(None if a.decision is None else a.decision.probabilities)
        for i, a in zip(ids, answers, strict=True)
    }
    return kinds, answers


def read_pairs(
    pairs: Sequence[tuple[str, str]],
    narratives: Sequence[Candidate],
    texts: Mapping[str, str],
    *,
    decider: Decider[Any],
    settings: SupportConfig,
    concurrency: int,
) -> list[Assignment]:
    """Return System 1's verdict on each (narrative id, chunk) pair.

    Each chunk is read once, about every narrative it is paired with, up to
    `narratives_per_request` questions a call; `texts` maps chunk ids to texts.
    """
    return support_loop.assign_groups(
        support_steps.pair_groups(pairs, narratives),
        texts,
        decider=decider,
        settings=settings,
        concurrency=concurrency,
    )

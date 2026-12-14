"""Gathering: each sentence is one call for every narrative that may quote it."""

import threading

from attrs import define, field

from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    Decision,
    DecisionFailed,
    Question,
)
from fimi_interprt_agent.pipeline.steps.evidence import loop
from fimi_interprt_agent.pipeline.steps.evidence.steps import (
    EvidenceConfig,
    Narrative,
    Supporter,
)


@define
class KeywordDecider(Decider[DeciderConfig]):
    """Decider that says a sentence states a narrative when they share a word.

    It fails on a sentence holding `broken` and keeps the size of each call.
    """

    batch_sizes: list[int] = field(factory=list)
    _lock: threading.Lock = field(factory=threading.Lock)

    def decide(self, state: str, question: Question) -> Decision:
        if "broken" in state:
            raise DecisionFailed("bad reply")
        sentence = question.instructions.split('"')[1]
        words = {w.strip(".") for w in state.lower().split()}
        answer = "states" if set(sentence.lower().split()) & words else "unrelated"
        probabilities = {name: float(name == answer) for name in question.answers}
        return Decision(answer, probabilities, 1.0, input_tokens=2, output_tokens=1)

    def decide_all(self, state: str, questions) -> list[Decision]:
        with self._lock:
            self.batch_sizes.append(len(questions))
        return [self.decide(state, q) for q in questions]


TEXTS = {
    "a": "Bread rose. Nothing else.",
    "b": "Bread and milk rose.",
    "c": "Milk is broken here.",
}


def _supporter(narrative, rep, states=0.9):
    return Supporter(narrative, rep, (rep,), states, 0, len(TEXTS[rep]))


def test_quotes_come_from_the_stating_sentences_with_offsets_and_a_status():
    decider = KeywordDecider(DeciderConfig(kind="keyword"))
    narratives = [
        Narrative("n1", "bread", "selected"),
        Narrative("n2", "milk", "review"),
    ]
    supporters = {
        "n1": [_supporter("n1", "a"), _supporter("n1", "b")],
        "n2": [_supporter("n2", "b"), _supporter("n2", "c")],
    }

    found = loop.gather(
        narratives,
        supporters,
        TEXTS,
        {},
        decider=decider,
        settings=EvidenceConfig(),
        narratives_per_request=20,
        keep=8,
        concurrency=2,
    )

    first, second = found
    assert [(q.message_id, q.start, q.end) for q in first.quotes] == [
        ("a", 0, 11),
        ("b", 0, 20),
    ]
    assert (first.status, first.reported, first.decisions) == ("ok", 2, 3)
    assert (second.status, second.decisions_unanswered) == ("thin", 1)
    # The sentence of b is asked once for both narratives.
    assert sorted(decider.batch_sizes) == [1, 1, 1, 2]


def test_a_narrative_without_supporters_is_thin_and_asks_nothing():
    decider = KeywordDecider(DeciderConfig(kind="keyword"))

    (found,) = loop.gather(
        [Narrative("n", "bread", "review")],
        {},
        TEXTS,
        {},
        decider=decider,
        settings=EvidenceConfig(),
        narratives_per_request=20,
        keep=8,
        concurrency=1,
    )

    assert (found.status, found.quotes, decider.batch_sizes) == ("thin", (), [])

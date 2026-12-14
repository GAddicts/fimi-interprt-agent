"""Gathering: picks per text, then each candidate is one call for all its narratives."""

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


def _words(text):
    return {w.strip(".") for w in text.lower().split()}


@define
class KeywordDecider(Decider[DeciderConfig]):
    """Decider that says a sentence states a narrative when they share a word.

    A pick question, whose state is the narrative, picks the last sentence that
    shares a word with it. It fails on a sentence holding `broken`, and keeps
    the size of each call and the names of the questions asked.
    """

    batch_sizes: list[int] = field(factory=list)
    names: list[str] = field(factory=list)
    _lock: threading.Lock = field(factory=threading.Lock)

    def decide(self, state: str, question: Question) -> Decision:
        if "broken" in state:
            raise DecisionFailed("bad reply")
        if question.name == "sentence":
            shared = [
                k for k, v in question.answers.items() if _words(v) & _words(state)
            ]
            answer = shared[-1] if shared else "none"
        else:
            sentence = question.instructions.split('"')[1]
            answer = "states" if _words(sentence) & _words(state) else "unrelated"
        probabilities = {name: float(name == answer) for name in question.answers}
        return Decision(answer, probabilities, 1.0, input_tokens=2, output_tokens=1)

    def decide_all(self, state: str, questions) -> list[Decision]:
        with self._lock:
            self.batch_sizes.append(len(questions))
            self.names.extend(q.name for q in questions)
        return [self.decide(state, q) for q in questions]


TEXTS = {
    "a": "Bread rose. Nothing else.",
    "b": "Bread and milk rose.",
    "c": "Milk is broken here.",
}


def _supporter(narrative, rep, states=0.9):
    return Supporter(narrative, rep, (rep,), states, 0, len(TEXTS[rep]))


def test_every_sentence_is_asked_alone_and_quotes_keep_offsets_and_a_status():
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
        settings=EvidenceConfig(method="every"),
        narratives_per_request=20,
        keep=8,
        concurrency=2,
    )

    first, second = found
    assert [(q.message_id, q.start, q.end) for q in first.quotes] == [
        ("a", 0, 11),
        ("b", 0, 20),
    ]
    assert (first.status, first.reported, first.decisions, first.calls) == (
        "ok",
        2,
        3,
        3,
    )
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


def _gather(decider, narratives, supporters, settings):
    return loop.gather(
        narratives,
        supporters,
        TEXTS,
        {},
        decider=decider,
        settings=settings,
        narratives_per_request=20,
        keep=8,
        concurrency=1,
    )


def test_pick_asks_once_per_text_and_verifies_only_the_pick():
    decider = KeywordDecider(DeciderConfig(kind="keyword"))

    (found,) = _gather(
        decider,
        [Narrative("n", "nothing", "selected")],
        {"n": [_supporter("n", "a")]},
        EvidenceConfig(),
    )

    assert decider.names == ["sentence", "states"]
    assert [(q.start, q.end) for q in found.quotes] == [(12, 25)]
    assert (found.calls, found.decisions, found.sentences) == (2, 2, 1)


def test_groups_of_one_sentence_skip_the_pick():
    decider = KeywordDecider(DeciderConfig(kind="keyword"))

    _gather(
        decider,
        [Narrative("n", "bread", "selected")],
        {"n": [_supporter("n", "a")]},
        EvidenceConfig(sentences_per_question=1),
    )

    assert decider.names == ["states", "states"]


def test_a_failed_pick_leaves_its_group_without_a_candidate():
    decider = KeywordDecider(DeciderConfig(kind="keyword"))

    (found,) = _gather(
        decider,
        [Narrative("n", "broken", "selected")],
        {"n": [_supporter("n", "a")]},
        EvidenceConfig(),
    )

    assert (found.quotes, found.decisions_unanswered, decider.names) == (
        (),
        1,
        ["sentence"],
    )

"""Assigning: every passage of every representative is asked about every narrative."""

import threading

from attrs import define, field

from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    Decision,
    Question,
)
from fimi_interprt_agent.pipeline.steps.sampling.passages import Passage
from fimi_interprt_agent.pipeline.steps.support import loop, steps
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Candidate,
    SupportConfig,
    Unit,
)


@define
class KeywordDecider(Decider[DeciderConfig]):
    """Decider that says a text states a narrative when they share a word.

    It keeps every text it was asked about and the size of each call.
    """

    states: list[str] = field(factory=list)
    batch_sizes: list[int] = field(factory=list)
    _lock: threading.Lock = field(factory=threading.Lock)

    def decide(self, state: str, question: Question) -> Decision:
        sentence = question.instructions.split('"')[1]
        shared = set(sentence.lower().split()) & set(state.lower().split())
        answer = "states" if shared else "unrelated"
        probabilities = {name: float(name == answer) for name in question.answers}
        return Decision(answer, probabilities, 1.0, input_tokens=1, output_tokens=1)

    def decide_all(self, state: str, questions) -> list[Decision]:
        with self._lock:
            self.states.append(state)
            self.batch_sizes.append(len(questions))
        return [self.decide(state, q) for q in questions]


def _decider() -> KeywordDecider:
    return KeywordDecider(DeciderConfig(kind="keyword"))


def test_a_long_texts_verdict_comes_from_its_best_passage_with_its_offsets():
    texts = {"r": "nothing here\n\nbread rises"}
    decider = _decider()

    (found,) = loop.assign(
        [Candidate("n", "bread prices", "s")],
        [Unit("r", ("r",))],
        texts,
        decider=decider,
        settings=SupportConfig(passage_chars=14),
        concurrency=2,
    )

    assert sorted(decider.states) == ["bread rises", "nothing here"]
    assert (found.verdict, found.passage, found.decisions) == (
        "states",
        Passage(14, 25),
        2,
    )


def test_only_the_representative_is_asked_and_stands_for_its_family():
    texts = {"r": "bread", "m": "never asked"}
    decider = _decider()

    found = loop.assign(
        [Candidate("n", "bread", "s")],
        [Unit("r", ("r", "m"))],
        texts,
        decider=decider,
        settings=SupportConfig(),
        concurrency=1,
    )

    assert decider.states == ["bread"]
    assert [(a.representative_id, a.verdict) for a in found] == [("r", "states")]


def test_narratives_are_asked_in_batches_of_narratives_per_request():
    candidates = [Candidate(f"n{i}", f"word{i}", "s") for i in range(5)]
    decider = _decider()

    found = loop.assign(
        candidates,
        [Unit("r", ("r",))],
        {"r": "word3"},
        decider=decider,
        settings=SupportConfig(narratives_per_request=2),
        concurrency=1,
    )

    assert sorted(decider.batch_sizes) == [1, 2, 2]
    assert [a.narrative_id for a in found if a.supports] == ["n3"]


def test_each_group_asks_only_its_own_units_about_its_own_candidates():
    texts = {"r1": "bread", "r2": "milk"}
    decider = _decider()

    found = loop.assign_groups(
        [
            ([Candidate("n1", "bread", "s")], [Unit("r1", ("r1",))]),
            (
                [Candidate("n2", "milk", "s")],
                [Unit("r1", ("r1",)), Unit("r2", ("r2",))],
            ),
        ],
        texts,
        decider=decider,
        settings=SupportConfig(),
        concurrency=2,
    )

    assert [(a.narrative_id, a.representative_id, a.verdict) for a in found] == [
        ("n1", "r1", "states"),
        ("n2", "r1", "unrelated"),
        ("n2", "r2", "states"),
    ]


def test_listed_pairs_ask_each_message_once_about_all_its_narratives():
    candidates = [Candidate("n1", "bread", "s"), Candidate("n2", "milk", "s")]
    groups = steps.pair_groups([("n2", "m1"), ("n1", "m1"), ("n2", "m2")], candidates)
    decider = _decider()

    found = loop.assign_groups(
        groups,
        {"m1": "bread", "m2": "milk"},
        decider=decider,
        settings=SupportConfig(),
        concurrency=1,
    )

    assert decider.batch_sizes == [2, 1]
    assert [(a.narrative_id, a.representative_id, a.verdict) for a in found] == [
        ("n1", "m1", "states"),
        ("n2", "m1", "unrelated"),
        ("n2", "m2", "states"),
    ]


def test_confirm_reads_the_stored_passage_of_each_pair_once():
    # Read whole, both texts would state the narrative; their passages differ.
    texts = {"r": "nothing here\n\nbread rises", "s": "bread\n\nnothing here"}
    pairs = [
        steps.Pair("n", "bread prices", "r", Passage(14, 25)),
        steps.Pair("n", "bread prices", "s", Passage(7, 19)),
    ]

    found = loop.confirm(pairs, texts, decider=_decider(), concurrency=2)

    assert [(c.representative_id, c.confirmed) for c in found] == [
        ("r", True),
        ("s", False),
    ]

"""Evidence rules: sentences slice back from their offsets, picks and statuses."""

import pytest
from pydantic import ValidationError

from fimi_interprt_agent.pipeline.models.decisions.base import Decision
from fimi_interprt_agent.pipeline.steps.evidence import steps
from fimi_interprt_agent.pipeline.steps.evidence.steps import (
    EvidenceConfig,
    Scored,
    Sentence,
    Supporter,
)
from fimi_interprt_agent.pipeline.steps.support.steps import MessageInfo


def _texts(text, found):
    return [text[s.start : s.end] for s in found]


def test_latin_sentences_end_at_final_marks_and_line_breaks_with_offsets():
    text = 'First one. "Second?" Third 3.5 times!\nFourth line\n\n  Fifth...'

    found = steps.split_sentences(text)

    assert _texts(text, found) == [
        "First one.",
        '"Second?"',
        "Third 3.5 times!",
        "Fourth line",
        "Fifth...",
    ]


def test_cyrillic_sentences_split_the_same_way_with_offsets_into_the_text():
    text = (
        "\u041f\u0435\u0440\u0432\u043e\u0435. "
        "\u0412\u0442\u043e\u0440\u043e\u0435! "
        "\u0422\u0440\u0435\u0442\u044c\u0435"
    )

    found = steps.split_sentences(text)

    assert _texts(text, found) == [
        "\u041f\u0435\u0440\u0432\u043e\u0435.",
        "\u0412\u0442\u043e\u0440\u043e\u0435!",
        "\u0422\u0440\u0435\u0442\u044c\u0435",
    ]


def test_full_width_marks_end_a_sentence_without_a_space():
    text = "\u4e00\u4e8c\u3002\u4e09\u56db\uff01"

    found = steps.split_sentences(text)

    assert _texts(text, found) == ["\u4e00\u4e8c\u3002", "\u4e09\u56db\uff01"]


def test_sentences_of_a_passage_keep_offsets_in_the_whole_text():
    text = "Skip this. Keep this one. And this."

    found = steps.split_sentences(text, start=11, end=len(text))

    assert (found[0], _texts(text, found)) == (
        Sentence(11, 25),
        ["Keep this one.", "And this."],
    )


def test_pieces_without_a_letter_or_digit_are_no_sentence():
    assert steps.split_sentences("--- . !!\n\n") == []


def _info(**sources):
    return {m: MessageInfo("c", s, None) for m, s in sources.items()}


def _supporter(rep, states):
    return Supporter("n", rep, (rep,), states, 0, 1)


def test_texts_are_picked_by_probability_with_distinct_sources_first():
    supporters = [_supporter("a", 0.9), _supporter("b", 0.8), _supporter("c", 0.7)]
    info = _info(a="s1", b="s1", c="s2")

    picked = steps.pick_texts(
        supporters, info, settings=EvidenceConfig(texts_per_narrative=2)
    )

    assert [s.representative_id for s in picked] == ["a", "c"]


def test_candidates_leave_out_sentences_longer_than_max_quote_chars():
    text = "Short one. This sentence is much longer."
    supporter = Supporter("n", "a", ("a",), 0.9, 0, len(text))

    found = steps.candidates(
        supporter, text, settings=EvidenceConfig(max_quote_chars=10)
    )

    assert _texts(text, found) == ["Short one."]


def _scored(message, start, states):
    return Scored("n", message, Sentence(start, start + 1), states)


def test_quotes_are_the_best_sentence_of_each_text_at_or_above_the_cutoff():
    texts = {"a": "xy", "b": "xy", "c": "xy"}
    scored = [
        _scored("a", 0, 0.6),
        _scored("a", 1, 0.9),
        _scored("b", 0, 0.5),
        _scored("c", 0, 0.49),
        _scored("c", 1, None),
    ]

    quotes = steps.pick_quotes(
        scored, texts, _info(), settings=EvidenceConfig(sentence_cutoff=0.5), keep=5
    )

    assert [(q.message_id, q.text, q.rank) for q in quotes] == [
        ("a", "y", 1),
        ("b", "x", 2),
    ]


def test_quotes_prefer_distinct_sources_and_stop_at_keep():
    texts = {"a": "x", "b": "x", "c": "x"}
    scored = [_scored("a", 0, 0.9), _scored("b", 0, 0.8), _scored("c", 0, 0.7)]

    quotes = steps.pick_quotes(
        scored, texts, _info(a="s", b="s", c="t"), settings=EvidenceConfig(), keep=2
    )

    assert [q.message_id for q in quotes] == ["a", "c"]


def test_one_family_is_single_text_whatever_its_quotes():
    assert steps.status_of(1, 1, settings=EvidenceConfig()) == "single_text"


def test_min_quotes_from_two_families_is_ok_and_one_fewer_is_thin():
    settings = EvidenceConfig(min_quotes=2)

    assert (
        steps.status_of(2, 2, settings=settings),
        steps.status_of(5, 1, settings=settings),
    ) == ("ok", "thin")


def test_min_quotes_above_quotes_per_narrative_is_refused():
    with pytest.raises(ValidationError, match=r"evidence\.min_quotes"):
        EvidenceConfig(min_quotes=4, quotes_per_narrative=3)


def test_sources_of_counts_distinct_sources_of_all_members():
    supporter = Supporter("n", "a", ("a", "b", "c"), 0.9, 0, 1)

    assert (
        steps.sources_of([supporter], _info(a="s", b="s", c="t")),
        steps.sources_of([supporter], {}),
    ) == (2, None)


def test_groups_are_consecutive_and_at_most_size_long():
    sentences = [Sentence(i, i + 1) for i in range(5)]

    found = steps.groups(sentences, size=2)

    assert [len(g) for g in found] == [2, 2, 1]


def test_pick_question_has_one_answer_per_sentence_and_none():
    question = steps.pick_question(["First.", "Second."])

    assert dict(question.answers) == {
        "s1": "First.",
        "s2": "Second.",
        "none": "none of these sentences states the claim",
    }


def test_the_pick_is_the_likeliest_sentence_even_when_none_leads():
    group = [Sentence(0, 1), Sentence(2, 3)]
    decision = Decision("none", {"s1": 0.1, "s2": 0.3, "none": 0.6}, 0.5, 0, 0)

    assert steps.picked(decision, group) == Sentence(2, 3)

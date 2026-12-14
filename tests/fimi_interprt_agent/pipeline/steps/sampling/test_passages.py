"""Passages: a long text splits at blank lines, then sentence ends, then the limit."""

from fimi_interprt_agent.pipeline.steps.sampling import passages
from fimi_interprt_agent.pipeline.steps.sampling.passages import Passage


def _texts(text: str, limit: int) -> list[str]:
    return [text[p.start : p.end] for p in passages.split(text, passage_chars=limit)]


def test_text_within_the_limit_is_one_passage():
    assert passages.split("short text", passage_chars=10) == (Passage(0, 10),)


def test_empty_text_is_one_empty_passage():
    assert passages.split("", passage_chars=5) == (Passage(0, 0),)


def test_paragraphs_are_packed_while_they_fit_and_split_at_blank_lines():
    text = "aaaa\n\nbbbb\n\ncccc"

    assert _texts(text, 10) == ["aaaa\n\nbbbb", "cccc"]


def test_offsets_point_into_the_original_text():
    text = "aaaa\n \n\nbbbbbb"

    assert passages.split(text, passage_chars=8) == (Passage(0, 4), Passage(8, 14))


def test_a_paragraph_over_the_limit_splits_at_sentence_ends():
    text = "One two. Three four! Five six?\n\nEnd."

    assert _texts(text, 21) == ["One two. Three four!", "Five six?\n\nEnd."]


def test_a_sentence_over_the_limit_is_cut_at_the_limit():
    assert _texts("abcdefghij", 4) == ["abcd", "efgh", "ij"]


def test_first_returns_the_text_of_the_first_passage():
    assert passages.first("aaaa\n\nbbbb", passage_chars=5) == "aaaa"

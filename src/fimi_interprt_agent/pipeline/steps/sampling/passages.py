"""Split a text into passages at paragraph and sentence boundaries, with offsets."""

import re
from collections.abc import Iterator

from attrs import frozen

_PARAGRAPH_BREAK = re.compile(r"\n[ \t\r\f\v]*\n\s*")
_SENTENCE_END = re.compile(r"(?<=[.!?\u2026])\s+")


@frozen
class Passage:
    """A part of a text: `text[start:end]` of the original."""

    start: int
    end: int


def split(text: str, *, passage_chars: int) -> tuple[Passage, ...]:
    """Return the passages of `text`, each at most `passage_chars` characters long.

    Whole paragraphs, separated by blank lines, are packed into a passage while it
    fits; a longer paragraph is packed sentence by sentence, and a longer sentence
    is cut at the limit. A text within the limit is one passage; an empty text is
    one empty passage.
    """
    if len(text) <= passage_chars:
        return (Passage(0, len(text)),)
    pieces: list[tuple[int, int]] = []
    for start, end in _spans(text, _PARAGRAPH_BREAK, 0, len(text)):
        if end - start <= passage_chars:
            pieces.append((start, end))
            continue
        for s_start, s_end in _spans(text, _SENTENCE_END, start, end):
            pieces.extend(
                (cut, min(cut + passage_chars, s_end))
                for cut in range(s_start, s_end, passage_chars)
            )
    return tuple(_packed(pieces, passage_chars))


def first(text: str, *, passage_chars: int) -> str:
    """Return the first passage of `text`."""
    passage = split(text, passage_chars=passage_chars)[0]
    return text[passage.start : passage.end]


def _spans(
    text: str, separator: re.Pattern[str], start: int, end: int
) -> Iterator[tuple[int, int]]:
    """Yield the non-empty spans of `text[start:end]` between matches of `separator`."""
    position = start
    for match in separator.finditer(text, start, end):
        if match.start() > position:
            yield position, match.start()
        position = match.end()
    if end > position:
        yield position, end


def _packed(pieces: list[tuple[int, int]], limit: int) -> Iterator[Passage]:
    """Yield passages of consecutive pieces whose span stays within `limit`."""
    start, end = pieces[0]
    for p_start, p_end in pieces[1:]:
        if p_end - start <= limit:
            end = p_end
        else:
            yield Passage(start, end)
            start, end = p_start, p_end
    yield Passage(start, end)

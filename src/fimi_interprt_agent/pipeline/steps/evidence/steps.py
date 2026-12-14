"""Pure steps of evidence: sentences, the texts and quotes picked, and the status."""

import re
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, Self

from attrs import frozen
from pydantic import Field, PositiveInt, model_validator

from nuikit.config import Schema

from fimi_interprt_agent.pipeline.models.decisions.base import Decision, Question
from fimi_interprt_agent.pipeline.steps.support.steps import MessageInfo

type EvidenceStatus = Literal["ok", "single_text", "thin"]
type Method = Literal["pick", "every"]

_EVIDENCE_STATUSES: tuple[EvidenceStatus, ...] = ("ok", "single_text", "thin")
# Statuses of the naming step whose narratives get evidence.
_QUOTED_STATUSES = ("selected", "review")

_NONE = "none"
# Sentence-final marks of many scripts: Latin and Cyrillic stops, the ellipsis, the
# double marks, Armenian, Arabic, Urdu, Devanagari, Ethiopic and full-width CJK.
_FINAL = (
    ".!?\u2026\u203c\u2047\u2048\u2049\u0589\u055c\u055e\u061f\u06d4"
    "\u0964\u0965\u1362\u1367\u3002\uff01\uff0e\uff1f\uff61"
)
# Full-width marks end a sentence with no space after them.
_FULL_WIDTH = "\u3002\uff01\uff1f\uff61"
_CLOSING = "\"')\\]\u00bb\u2019\u201d\u203a\u300d\u300f\uff09"
_END = re.compile(
    rf"[{_FINAL}]+[{_CLOSING}]*(?=\s|$)|[{_FULL_WIDTH}]+[{_CLOSING}]*"
    r"|(?P<line>[\n\r\v\f\x85\u2028\u2029])"
)


class EvidenceConfig(Schema):
    """How sentences that state a narrative are chosen as its quotes."""

    texts_per_narrative: PositiveInt = Field(
        default=12,
        description="provisional; supporting texts whose passage is split into "
        "sentences, one per duplicate family",
    )
    quotes_per_narrative: PositiveInt = Field(
        default=3,
        description="provisional; quotes reported and counted against min_quotes, "
        "at most one per text; evidence.parquet keeps up to summary.quotes_shown "
        "ranked sentences besides",
    )
    min_quotes: PositiveInt = Field(
        default=2,
        description="provisional; fewer reported quotes: thin, unless one family "
        "states the narrative (single_text)",
    )
    max_quote_chars: PositiveInt = Field(
        default=400,
        description="provisional; a longer sentence is never asked about or quoted",
    )
    sentence_cutoff: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="provisional; a sentence is quotable from this probability "
        "of `states`, read alone",
    )
    method: Method = Field(
        default="pick",
        description="pick|every; pick: System 1 first picks one sentence per text, "
        "per sentences_per_question group, and only the picks are asked about "
        "alone; every: each sentence is asked about alone",
    )
    sentences_per_question: PositiveInt = Field(
        default=40,
        description="provisional; pick only: a passage with more sentences is "
        "picked from in consecutive groups this large",
    )

    @model_validator(mode="after")
    def _quotes_in_order(self) -> Self:
        if self.min_quotes > self.quotes_per_narrative:
            raise ValueError(
                f"min_quotes {self.min_quotes} is above quotes_per_narrative "
                f"{self.quotes_per_narrative}; lower evidence.min_quotes or raise "
                "evidence.quotes_per_narrative"
            )
        return self


@frozen
class Sentence:
    """A sentence of a text: `text[start:end]` of the original."""

    start: int
    end: int


@frozen
class Narrative:
    """A narrative of a naming run that may get evidence."""

    id: str
    sentence: str
    status: str


@frozen
class Supporter:
    """A duplicate family that states a narrative, and the passage that states it.

    The passage's offsets are in the representative's text.
    """

    narrative_id: str
    representative_id: str
    members: tuple[str, ...]
    states: float
    passage_start: int
    passage_end: int


@frozen
class Scored:
    """A sentence of one text and its probability of stating a narrative.

    `states` is None when System 1 gave no answer.
    """

    narrative_id: str
    message_id: str
    sentence: Sentence
    states: float | None


@frozen
class Quote:
    """A sentence kept for a narrative, verbatim, ranked from 1."""

    narrative_id: str
    message_id: str
    start: int
    end: int
    text: str
    states: float
    rank: int


@frozen
class Evidence:
    """A narrative's quotes and status, and what asking about its sentences cost.

    `quotes` holds every sentence kept, ranked; the first `reported` are its
    quotes. `sources` counts the distinct sources of a `single_text` narrative's
    members, None otherwise or when no source is known. `sentences` counts the
    sentences asked about alone; `calls` the calls whose first question was this
    narrative's, so that summing them counts each call once; `decisions` every
    question, picks included.
    """

    narrative_id: str
    status: EvidenceStatus
    quotes: tuple[Quote, ...]
    reported: int
    families: int
    texts_read: int
    sentences: int
    sources: int | None
    calls: int
    decisions: int
    decisions_unanswered: int
    input_tokens: int
    output_tokens: int


def is_quoted(narrative: Narrative) -> bool:
    """Tell whether a narrative's status is one that gets evidence."""
    return narrative.status in _QUOTED_STATUSES


def groups(sentences: Sequence[Sentence], *, size: int) -> list[list[Sentence]]:
    """Return `sentences` in consecutive groups of at most `size`."""
    return [list(sentences[i : i + size]) for i in range(0, len(sentences), size)]


def pick_question(sentences: Sequence[str]) -> Question:
    """Return the question which of `sentences` states the claim of the state.

    Answer `s1` is the first sentence, `s2` the second and so on; `none` says no
    sentence does.
    """
    answers = {f"s{n}": s for n, s in enumerate(sentences, start=1)}
    answers[_NONE] = "none of these sentences states the claim"
    return Question(
        name="sentence",
        instructions="Which of these sentences, read alone, states the claim of the "
        "text?",
        answers=answers,
    )


def picked(decision: Decision, group: Sequence[Sentence]) -> Sentence:
    """Return the sentence of `group` with the largest probability, the first on ties.

    The answer `none` is left out, so a pick is always verified on its own.
    """
    best = max(
        range(len(group)), key=lambda i: (decision.probabilities[f"s{i + 1}"], -i)
    )
    return group[best]


def split_sentences(
    text: str, *, start: int = 0, end: int | None = None
) -> list[Sentence]:
    """Return the sentences of `text[start:end]`, with offsets in `text`.

    A sentence ends at a sentence-final mark (with any closing quotes or brackets)
    followed by a space or the end, after a full-width mark, or at a line break.
    Surrounding whitespace is left out, and a piece with no letter or digit is no
    sentence.
    """
    stop = len(text) if end is None else end
    cuts: list[tuple[int, int]] = []
    position = start
    for match in _END.finditer(text, start, stop):
        if match.group("line") is None:
            cuts.append((position, match.end()))
        else:
            cuts.append((position, match.start()))
        position = match.end()
    cuts.append((position, stop))
    found = []
    for a, b in cuts:
        piece = text[a:b]
        stripped = piece.strip()
        if not any(c.isalnum() for c in stripped):
            continue
        left = a + len(piece) - len(piece.lstrip())
        found.append(Sentence(left, left + len(stripped)))
    return found


def _distinct_first[T](
    ranked: Sequence[T], source_of: Iterable[str | None], count: int
) -> list[T]:
    """Return up to `count` of `ranked`, first those of a source not yet taken.

    An item with no source counts as its own. Each pass keeps the rank order.
    """
    sources = list(source_of)
    seen: set[str] = set()
    first, rest = [], []
    for item, source in zip(ranked, sources, strict=True):
        if source is None or source not in seen:
            first.append(item)
            if source is not None:
                seen.add(source)
        else:
            rest.append(item)
    return (first + rest)[:count]


def pick_texts(
    supporters: Sequence[Supporter],
    info: Mapping[str, MessageInfo],
    *,
    settings: EvidenceConfig,
) -> list[Supporter]:
    """Return up to `texts_per_narrative` supporting families to read.

    The highest probability of `states` first, ties by representative; those of a
    source not yet taken come before the rest. A family's source is its
    representative's.
    """
    ranked = sorted(supporters, key=lambda s: (-s.states, s.representative_id))
    return _distinct_first(
        ranked,
        (_source(info, s.representative_id) for s in ranked),
        settings.texts_per_narrative,
    )


def candidates(
    supporter: Supporter, text: str, *, settings: EvidenceConfig
) -> list[Sentence]:
    """Return the sentences of a family's stating passage short enough to quote."""
    return [
        s
        for s in split_sentences(
            text, start=supporter.passage_start, end=supporter.passage_end
        )
        if s.end - s.start <= settings.max_quote_chars
    ]


def pick_quotes(
    scored: Sequence[Scored],
    texts: Mapping[str, str],
    info: Mapping[str, MessageInfo],
    *,
    settings: EvidenceConfig,
    keep: int,
) -> list[Quote]:
    """Return up to `keep` quotes of one narrative, ranked.

    Only sentences at or above `sentence_cutoff` count, the best of each text; the
    highest probability first (ties by message and offset), those of a source not
    yet taken before the rest.
    """
    eligible = [
        s
        for s in scored
        if s.states is not None and s.states >= settings.sentence_cutoff
    ]
    eligible.sort(key=lambda s: (-(s.states or 0.0), s.message_id, s.sentence.start))
    best: dict[str, Scored] = {}
    for s in eligible:
        best.setdefault(s.message_id, s)
    ranked = list(best.values())
    kept = _distinct_first(ranked, (_source(info, s.message_id) for s in ranked), keep)
    return [
        Quote(
            narrative_id=s.narrative_id,
            message_id=s.message_id,
            start=s.sentence.start,
            end=s.sentence.end,
            text=texts[s.message_id][s.sentence.start : s.sentence.end],
            states=s.states or 0.0,
            rank=rank,
        )
        for rank, s in enumerate(kept, start=1)
    ]


def status_of(
    families: int, quotes: int, *, settings: EvidenceConfig
) -> EvidenceStatus:
    """Return the evidence status of a narrative stated by `families` families.

    One family is `single_text`; else at least `min_quotes` quotes, each from its
    own text, is `ok`; else `thin`.
    """
    if families == 1:
        return "single_text"
    return "ok" if quotes >= settings.min_quotes else "thin"


def sources_of(
    supporters: Sequence[Supporter], info: Mapping[str, MessageInfo]
) -> int | None:
    """Return the distinct sources of the supporters' members; None: none known."""
    found = {
        info[m].source
        for s in supporters
        for m in s.members
        if m in info and info[m].source is not None
    }
    return len(found) if found else None


def _source(info: Mapping[str, MessageInfo], message_id: str) -> str | None:
    known = info.get(message_id)
    return None if known is None else known.source


@frozen
class EvidenceSummary:
    """What the evidence step found and cost.

    `median_quotes` is over the narratives read, None without any;
    `decisions_per_s` is None when no time passed.
    """

    narratives: int
    statuses: Mapping[str, int]
    quotes: int
    median_quotes: float | None
    texts_read: int
    sentences: int
    calls: int
    decisions: int
    decisions_unanswered: int
    input_tokens: int
    output_tokens: int
    elapsed_s: float
    decisions_per_s: float | None


def summarise(evidence: Sequence[Evidence], *, elapsed_s: float) -> EvidenceSummary:
    """Return the figures of the evidence step over its narratives."""
    decisions = sum(e.decisions for e in evidence)
    statuses = Counter(e.status for e in evidence)
    return EvidenceSummary(
        narratives=len(evidence),
        statuses={s: statuses[s] for s in _EVIDENCE_STATUSES},
        quotes=sum(e.reported for e in evidence),
        median_quotes=(
            statistics.median(e.reported for e in evidence) if evidence else None
        ),
        texts_read=sum(e.texts_read for e in evidence),
        sentences=sum(e.sentences for e in evidence),
        calls=sum(e.calls for e in evidence),
        decisions=decisions,
        decisions_unanswered=sum(e.decisions_unanswered for e in evidence),
        input_tokens=sum(e.input_tokens for e in evidence),
        output_tokens=sum(e.output_tokens for e in evidence),
        elapsed_s=elapsed_s,
        decisions_per_s=decisions / elapsed_s if elapsed_s > 0 else None,
    )

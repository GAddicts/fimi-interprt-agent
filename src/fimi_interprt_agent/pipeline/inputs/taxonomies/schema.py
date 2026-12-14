"""The taxonomy file: topics with optional subtopics, and noise categories to drop."""

import re
from collections.abc import Sequence
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Answers the placement questions add to a taxonomy's own ids, in any letter case.
_RESERVED_IDS = frozenset({"other", "none"})
# The headings of the example lists in the old pipeline's topic texts.
_EXAMPLES_HEADING = re.compile(r"(?:Positive|Negative) examples:")


class _Entry(BaseModel):
    """Base of the taxonomy's entries: immutable, and no key the schema lacks."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Subtopic(_Entry):
    """One subtopic of a topic."""

    id: str = Field(min_length=1)
    name: str
    definition: str


class Topic(_Entry):
    """One topic, not named `other`; its subtopic ids are unique within it.

    `examples` holds lists of messages that do and do not carry the topic, "" for
    none.
    """

    id: str = Field(min_length=1)
    name: str
    definition: str
    examples: str = ""
    subtopics: tuple[Subtopic, ...] = ()

    @model_validator(mode="after")
    def _check_topic(self) -> Self:
        if self.name.casefold() == "other":
            raise ValueError(
                f"topic {self.id} is named {self.name}, the answer for no topic; "
                "rename it or remove it from the taxonomy file"
            )
        _check_ids([s.id for s in self.subtopics], f"subtopics of topic {self.id}")
        return self


class NoiseCategory(_Entry):
    """A kind of off-topic cluster that placement drops."""

    id: str = Field(min_length=1)
    definition: str


class Taxonomy(_Entry):
    """A whole taxonomy; topic ids and noise ids are each unique."""

    domain: str = ""
    topics: tuple[Topic, ...] = Field(min_length=1)
    noise: tuple[NoiseCategory, ...] = ()

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        _check_ids([t.id for t in self.topics], "topics")
        _check_ids([n.id for n in self.noise], "noise categories")
        return self


def split_examples(text: str) -> tuple[str, str]:
    """Return an old topic text's definition and its examples, both stripped.

    The examples start at the first "Positive examples:" or "Negative examples:"
    heading; a text without one is all definition.
    """
    heading = _EXAMPLES_HEADING.search(text)
    if heading is None:
        return text.strip(), ""
    return text[: heading.start()].strip(), text[heading.start() :].strip()


def _check_ids(ids: Sequence[str], where: str) -> None:
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(f"{where} repeat the ids {', '.join(repeated)}")
    reserved = sorted({i for i in ids if i.casefold() in _RESERVED_IDS})
    if reserved:
        raise ValueError(
            f"{where} use the reserved ids {', '.join(reserved)}; "
            "rename them in the taxonomy file"
        )

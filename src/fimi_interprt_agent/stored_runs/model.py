"""Records of a stored run: messages, clusters, analyst reviews and the taxonomy."""

from collections.abc import Mapping
from datetime import datetime

from attrs import frozen


@frozen
class Message:
    """One message with its original and translated text."""

    id: str
    text: str
    translated_text: str
    source: str
    url: str
    time: datetime | None


@frozen
class Cluster:
    """One cluster; `selected_ids` are the members the old pipeline picked."""

    id: str
    number: int
    narrative: str
    summary: str
    topic_code: str
    subtopic_code: str
    member_ids: tuple[str, ...]
    selected_ids: tuple[str, ...]


@frozen
class Review:
    """The analyst's final taxonomy place and narrative for one cluster."""

    topic_code: str
    subtopic_code: str
    narrative: str


@frozen
class Subtopic:
    """One taxonomy entry: a subtopic with the topic it belongs to."""

    topic_code: str
    topic_name: str
    subtopic_code: str
    subtopic_name: str


@frozen
class StoredRun:
    """A whole stored run; `reviews` holds only the reviewed clusters."""

    run_id: str
    messages: Mapping[str, Message]
    clusters: tuple[Cluster, ...]
    reviews: Mapping[str, Review]
    taxonomy: tuple[Subtopic, ...]
    dropped_member_count: int

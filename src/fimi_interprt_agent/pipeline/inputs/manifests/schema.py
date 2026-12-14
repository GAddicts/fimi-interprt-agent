"""The manifest file: where one clustering run's parts are."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict


class _Part(BaseModel):
    """Base of the manifest's parts: immutable, and no key the schema lacks."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class MessagesPart(_Part):
    """The messages table; `cluster_column` is null for a message in no cluster.

    `source_column`, `time_column` and `url_column` name the columns with a
    message's channel, posting time and link; None when the table has none.
    """

    path: Path
    id_column: str
    text_column: str
    cluster_column: str
    source_column: str | None = None
    time_column: str | None = None
    url_column: str | None = None


class ClustersPart(_Part):
    """The clusters table."""

    path: Path
    id_column: str


class EmbeddingsPart(_Part):
    """The NPZ with `ids` and `vectors`, and the model revision that made it."""

    path: Path
    model: str
    revision: str


class Manifest(_Part):
    """One clustering run; relative paths are relative to the manifest's folder."""

    version: Literal[1]
    run_id: str
    messages: MessagesPart
    clusters: ClustersPart
    embeddings: EmbeddingsPart

"""The manifest file: where one clustering run's parts are."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict


class _Part(BaseModel):
    """Base of the manifest's parts: immutable, and no key the schema lacks."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class MessagesPart(_Part):
    """The messages table; `cluster_column` is null for a message in no cluster.

    A message in no cluster still belongs to the run: `place-clusters` gives it a
    topic and `name-clusters` compares it with the narratives selected for that
    topic, but it never shapes a cluster's placement or its narratives. A
    clustering tool's noise label, such as HDBSCAN's -1, is written as null.
    `source_column`, `time_column`, `url_column` and `title_column` name the
    columns with a message's channel, posting time, link and title; None when the
    table has none. Chunk naming shows the title above each of the message's
    chunks the writer reads.
    """

    path: Path
    id_column: str
    text_column: str
    cluster_column: str
    source_column: str | None = None
    time_column: str | None = None
    url_column: str | None = None
    title_column: str | None = None


class ClustersPart(_Part):
    """The clusters table."""

    path: Path
    id_column: str


class EmbeddingsPart(_Part):
    """The NPZ with `ids` and `vectors`, and the model revision that made it."""

    path: Path
    model: str
    revision: str


class ChunksPart(_Part):
    """The table of chunks cut from the messages, clustered on their own.

    `parent_column` holds the id of the message each chunk was cut from;
    `cluster_column` is null for a chunk in no cluster, as for messages.
    `embeddings` are the chunks' own vectors.
    """

    path: Path
    id_column: str
    parent_column: str
    text_column: str
    cluster_column: str
    embeddings: EmbeddingsPart


class Manifest(_Part):
    """One clustering run; relative paths are relative to the manifest's folder.

    `chunks` is None for a run that clustered only whole messages.
    """

    version: Literal[1]
    run_id: str
    messages: MessagesPart
    clusters: ClustersPart
    embeddings: EmbeddingsPart
    chunks: ChunksPart | None = None

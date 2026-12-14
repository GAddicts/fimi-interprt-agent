"""Choose which messages of a stored run a manifest gets, and the cluster of each."""

from datetime import datetime
from typing import Literal

from attrs import frozen

from nuikit.errors import DataError

from fimi_interprt_agent.evaluation.stored_runs.model import Cluster, StoredRun


@frozen
class Export:
    """The messages to write, sorted by id, with their text and cluster (None: none).

    `sources`, `times` and `urls` hold each message's channel, posting time (None:
    unknown) and link, in the same order.

    `left_out` counts the messages whose chosen text is empty, which are not written.
    """

    run_id: str
    message_ids: tuple[str, ...]
    texts: tuple[str, ...]
    cluster_ids: tuple[str | None, ...]
    sources: tuple[str, ...]
    times: tuple[datetime | None, ...]
    urls: tuple[str, ...]
    clusters: tuple[Cluster, ...]
    left_out: int


def export(stored: StoredRun, *, text: Literal["original", "translated"]) -> Export:
    """Return the messages of `stored` with a non-blank chosen text, and their clusters.

    Raises:
        DataError: A message belongs to two clusters.
    """
    cluster_of: dict[str, str] = {}
    for cluster in stored.clusters:
        for message_id in cluster.member_ids:
            if message_id in cluster_of:
                raise DataError(
                    f"message {message_id} is in clusters {cluster_of[message_id]} "
                    f"and {cluster.id}; a manifest gives each message one cluster, so "
                    "export the stored run again with one cluster per message"
                )
            cluster_of[message_id] = cluster.id
    kept: list[tuple[str, str]] = []
    for message_id in sorted(stored.messages):
        message = stored.messages[message_id]
        chosen = message.text if text == "original" else message.translated_text
        if chosen.strip():
            kept.append((message_id, chosen))
    return Export(
        run_id=stored.run_id,
        message_ids=tuple(message_id for message_id, _ in kept),
        texts=tuple(chosen for _, chosen in kept),
        cluster_ids=tuple(cluster_of.get(message_id) for message_id, _ in kept),
        sources=tuple(stored.messages[message_id].source for message_id, _ in kept),
        times=tuple(stored.messages[message_id].time for message_id, _ in kept),
        urls=tuple(stored.messages[message_id].url for message_id, _ in kept),
        clusters=stored.clusters,
        left_out=len(stored.messages) - len(kept),
    )

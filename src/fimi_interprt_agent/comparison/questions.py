"""Items to ask: does a message state the narrative of a cluster it may belong to."""

from typing import Literal

import numpy as np
from attrs import frozen

from fimi_interprt_agent.decisions.base import Question
from fimi_interprt_agent.stored_runs.model import Cluster, Message, StoredRun

type Origin = Literal["member", "outside"]


@frozen
class Item:
    """One message asked about one cluster's narrative; `state` is the text judged."""

    id: str
    cluster_id: str
    message_id: str
    origin: Origin
    state: str
    question: Question


def states_question(narrative: str) -> Question:
    """Return the question whether a text states `narrative`."""
    return Question(
        name="states",
        instructions=f'Does the text state this narrative: "{narrative}"?',
        answers={
            "states": "the text asserts the claim or passes it on without disputing it",
            "disputes": "the text denies or debunks the claim",
            "unrelated": "the text does neither",
        },
    )


def build(
    run: StoredRun,
    *,
    n_clusters: int,
    members_per_cluster: int,
    outside_per_cluster: int,
    text: Literal["original", "translated"] = "original",
    rng: np.random.Generator,
) -> list[Item]:
    """Return items for `n_clusters` random clusters, ordered by cluster number.

    Each cluster gets up to `members_per_cluster` random members, then up to
    `outside_per_cluster` random members of other clusters. `text` picks the field
    judged; messages whose chosen text is empty and clusters without a narrative
    are skipped.
    """
    clusters = sorted(
        (cluster for cluster in run.clusters if cluster.narrative),
        key=lambda cluster: cluster.id,
    )
    chosen = _sample(clusters, n_clusters, rng)
    owners: dict[str, set[str]] = {}
    for cluster in run.clusters:
        for message_id in cluster.member_ids:
            owners.setdefault(message_id, set()).add(cluster.id)
    texted = sorted(mid for mid in owners if _state(run.messages[mid], text))

    items: list[Item] = []
    for cluster in sorted(chosen, key=lambda cluster: cluster.number):
        own = sorted(
            mid for mid in set(cluster.member_ids) if _state(run.messages[mid], text)
        )
        outside = [mid for mid in texted if cluster.id not in owners[mid]]
        question = states_question(cluster.narrative)
        groups: tuple[tuple[Origin, list[str], int], ...] = (
            ("member", own, members_per_cluster),
            ("outside", outside, outside_per_cluster),
        )
        for origin, pool, size in groups:
            items.extend(
                _item(run, cluster, message_id, origin, question, text=text)
                for message_id in sorted(_sample(pool, size, rng))
            )
    return items


def _state(message: Message, text: Literal["original", "translated"]) -> str:
    return message.text if text == "original" else message.translated_text


def _sample[T](pool: list[T], size: int, rng: np.random.Generator) -> list[T]:
    picked = rng.choice(len(pool), size=min(size, len(pool)), replace=False)
    return [pool[i] for i in picked]


def _item(
    run: StoredRun,
    cluster: Cluster,
    message_id: str,
    origin: Origin,
    question: Question,
    *,
    text: Literal["original", "translated"],
) -> Item:
    return Item(
        id=f"{cluster.id}:{message_id}",
        cluster_id=cluster.id,
        message_id=message_id,
        origin=origin,
        state=_state(run.messages[message_id], text),
        question=question,
    )

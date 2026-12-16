"""Ask the store for the posts that link to a narrative's articles or lie near it."""

from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
from attrs import frozen
from numpy.typing import NDArray

from fimi_interprt_agent.pipeline.models.stores.base import NearPost, Store
from fimi_interprt_agent.pipeline.steps.support.steps import Candidate
from fimi_interprt_agent.pipeline.steps.tracing import steps
from fimi_interprt_agent.pipeline.steps.tracing.steps import PostTrace


@frozen
class Linked:
    """The link route's rows and the permalinks of the articles it looked for."""

    traces: Sequence[PostTrace]
    permalinks: Mapping[str, str]


def linked(
    supporting: Mapping[str, Sequence[str]],
    *,
    store: Store[Any],
    platforms_exclude: Collection[str],
) -> Linked:
    """Return the posts that link to an article supporting each narrative.

    Raises:
        StoreFailed: A query failed.
    """
    articles = steps.articles_of(supporting)
    permalinks = store.permalinks(articles) if articles else {}
    links = (
        store.linking(steps.link_keys(permalinks), platforms_exclude=platforms_exclude)
        if permalinks
        else []
    )
    return Linked(
        steps.link_traces(supporting, permalinks=permalinks, links=links), permalinks
    )


def nearest(
    candidates: Sequence[Candidate],
    vectors: NDArray[np.float32],
    *,
    store: Store[Any],
    k: int,
    platforms_exclude: Collection[str],
) -> dict[str, list[NearPost]]:
    """Return, by narrative, the posts nearest its sentence's vector, once each.

    Raises:
        StoreFailed: A query failed.
    """
    return {
        c.id: steps.nearest_posts(
            store.nearest(vector, k=k, platforms_exclude=platforms_exclude)
        )
        for c, vector in zip(candidates, vectors, strict=True)
    }

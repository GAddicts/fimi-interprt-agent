"""The store is asked only for what a route needs, and each near post once."""

from datetime import UTC, datetime

import numpy as np
from attrs import define, field

from fimi_interprt_agent.pipeline.models.stores.base import (
    LinkingPost,
    NearPost,
    Store,
    StoreConfig,
    VectorModel,
)
from fimi_interprt_agent.pipeline.steps.support.steps import Candidate
from fimi_interprt_agent.pipeline.steps.tracing import loop

AT = datetime(2026, 10, 3, tzinfo=UTC)


@define
class FakeStore(Store[StoreConfig]):
    """Store with fixed answers that records the methods called."""

    known: dict = field(factory=dict)
    called: list = field(factory=list)

    def check(self):
        return VectorModel("m", "m", 2)

    def nearest(self, vector, *, k, platforms_exclude):
        self.called.append("nearest")
        return [NearPost("p1", 0.6, "x.com", AT), NearPost("p1", 0.9, "x.com", AT)]

    def permalinks(self, message_ids):
        self.called.append("permalinks")
        return {m: self.known[m] for m in message_ids if m in self.known}

    def linking(self, keys, *, platforms_exclude):
        self.called.append("linking")
        return [LinkingPost("p2", "https://site.fr/x", "x.com", AT)]

    def texts(self, message_ids):
        return {}


def _store(**known):
    return FakeStore(StoreConfig(kind="fake"), known=known)


def test_narratives_without_articles_never_ask_the_store():
    store = _store()

    linked = loop.linked({"n1": []}, store=store, platforms_exclude=[])

    assert (linked.traces, store.called) == ([], [])


def test_articles_without_a_permalink_ask_for_no_links():
    store = _store()

    linked = loop.linked({"n1": ["a1"]}, store=store, platforms_exclude=[])

    assert (linked.traces, store.called) == ([], ["permalinks"])


def test_a_linking_post_traces_to_the_narrative_of_its_article():
    store = _store(a1="https://www.site.fr/x/")

    linked = loop.linked({"n1": ["a1"]}, store=store, platforms_exclude=[])

    assert (
        [(t.narrative_id, t.message_id) for t in linked.traces],
        linked.permalinks,
    ) == ([("n1", "p2")], {"a1": "https://www.site.fr/x/"})


def test_each_narrative_gets_its_near_posts_once():
    candidates = [Candidate("n1", "A.", "all"), Candidate("n2", "B.", "all")]
    vectors = np.zeros((2, 2), dtype=np.float32)

    found = loop.nearest(
        candidates, vectors, store=_store(), k=2, platforms_exclude=["news"]
    )

    assert {
        n: [(p.message_id, p.similarity) for p in ps] for n, ps in found.items()
    } == {
        "n1": [("p1", 0.9)],
        "n2": [("p1", 0.9)],
    }

"""Links to one page match and others do not; every post counts once per route."""

from datetime import UTC, datetime

import pytest

from fimi_interprt_agent.pipeline.models.stores.base import (
    LinkingPost,
    NearPost,
    link_key,
)
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Assignment,
    Candidate,
    ReadConfig,
)
from fimi_interprt_agent.pipeline.steps.tracing import steps

AT = datetime(2026, 10, 3, tzinfo=UTC)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("https://www.Site.FR/a/b/", "http://site.fr/a/b"),
        ("https://site.fr/a?utm_source=x&utm_medium=y#top", "https://site.fr/a"),
        ("https://site.fr/a?fbclid=1&xtor=RSS", "https://m.site.fr/a"),
        ("https://site.fr/a?b=2&a=1", "https://site.fr/a?a=1&b=2"),
        ("site.fr/a", "https://site.fr/a"),
    ],
)
def test_links_to_one_page_normalise_alike(first, second):
    assert steps.normalise_url(first) == steps.normalise_url(second)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("https://site.fr/a?id=1", "https://site.fr/a?id=2"),
        ("https://site.fr/Article", "https://site.fr/article"),
        ("https://site.fr/a", "https://other.fr/a"),
    ],
)
def test_links_to_other_pages_normalise_apart(first, second):
    assert steps.normalise_url(first) != steps.normalise_url(second)


def test_a_link_without_a_host_has_no_form():
    assert steps.normalise_url("") is None


@pytest.mark.parametrize(
    "url",
    [
        "https://www.Site.FR/a/b/?utm_source=x#top",
        "http://m.site.fr/a/b?id=3",
        "site.fr/a/b",
    ],
)
def test_links_that_normalise_alike_share_the_store_key(url):
    assert link_key(url) == link_key("https://site.fr/a/b")


def _link(post, url, platform="x.com"):
    return LinkingPost(post, url, platform, AT)


def test_a_post_traces_to_every_narrative_its_linked_article_supports():
    supporting = {"n1": ["a1", "a2"], "n2": ["a1"], "n3": []}
    permalinks = {"a1": "https://www.site.fr/x/", "a2": "https://site.fr/y"}
    links = [
        _link("p2", "https://site.fr/x?utm_campaign=c"),
        _link("p1", "http://site.fr/x"),
        _link("p1", "https://site.fr/x#again"),
        _link("p3", "https://site.fr/x?page=2"),
        _link("p4", "https://site.fr/y", platform="telegram"),
    ]

    traces = steps.link_traces(supporting, permalinks=permalinks, links=links)

    assert [(t.narrative_id, t.message_id, t.article_id) for t in traces] == [
        ("n1", "p1", "a1"),
        ("n1", "p2", "a1"),
        ("n1", "p4", "a2"),
        ("n2", "p1", "a1"),
        ("n2", "p2", "a1"),
    ]
    assert (
        {t.route for t in traces},
        traces[2].platform,
        traces[0].similarity,
        traces[0].verdict,
    ) == ({"link"}, "telegram", None, None)


def test_the_store_is_asked_for_the_keys_of_the_permalinks():
    keys = steps.link_keys({"a1": "https://www.site.fr/x/", "a2": "http://site.fr/x"})

    assert keys == {"site.fr/x"}


def test_articles_are_listed_once_in_first_order():
    assert steps.articles_of({"n1": ["a2", "a1"], "n2": ["a1", "a3"]}) == [
        "a2",
        "a1",
        "a3",
    ]


def test_a_post_near_by_several_chunks_counts_once_by_its_nearest():
    found = [
        NearPost("p1", 0.7, "x.com", AT),
        NearPost("p2", 0.9, "x.com", AT),
        NearPost("p1", 0.8, "x.com", AT),
    ]

    assert [(p.message_id, p.similarity) for p in steps.nearest_posts(found)] == [
        ("p2", 0.9),
        ("p1", 0.8),
    ]


def _assignment(narrative, post, verdict, states, *, decisions=1):
    return Assignment(
        narrative_id=narrative,
        representative_id=post,
        status="answered" if verdict else "failed",
        verdict=verdict,
        states=states,
        disputes=0.0 if verdict else None,
        passage=None,
        decisions=decisions,
        input_tokens=0,
        output_tokens=0,
    )


def test_a_near_post_gets_system_ones_verdict_or_none_when_unread():
    nearest = {
        "n1": [NearPost("p1", 0.9, "x.com", AT), NearPost("p2", 0.8, "tiktok", AT)]
    }

    traces = steps.semantic_traces(nearest, [_assignment("n1", "p1", "states", 0.9)])

    assert [(t.message_id, t.similarity, t.verdict, t.states) for t in traces] == [
        ("p1", 0.9, "states", 0.9),
        ("p2", 0.8, None, None),
    ]
    assert {t.route for t in traces} == {"semantic"}


def test_only_posts_with_a_text_are_grouped_for_system_one():
    candidates = [Candidate("n1", "A.", "all"), Candidate("n2", "B.", "all")]
    nearest = {
        "n1": [NearPost("p1", 0.9, "x.com", AT), NearPost("p2", 0.8, "x.com", AT)],
        "n2": [NearPost("p1", 0.7, "x.com", AT)],
    }

    groups = steps.semantic_groups(candidates, nearest=nearest, texts={"p1": "text"})

    assert [
        ([c.id for c in cs], [u.representative_id for u in us]) for cs, us in groups
    ] == [(["n1", "n2"], ["p1"])]


def test_the_estimate_counts_each_passage_of_each_post_per_narrative():
    candidates = [Candidate("n1", "A.", "all"), Candidate("n2", "B.", "all")]
    nearest = {
        "n1": [NearPost("p1", 0.9, "x.com", AT), NearPost("p2", 0.8, "x.com", AT)],
        "n2": [NearPost("p1", 0.7, "x.com", AT)],
    }
    texts = {"p1": "short", "p2": "one.\n\ntwo."}
    groups = steps.semantic_groups(candidates, nearest=nearest, texts=texts)

    estimate = steps.estimate_decisions(
        groups, texts, settings=ReadConfig(passage_chars=5)
    )

    assert estimate == 2 * 1 + 1 * 2


def test_the_summary_counts_posts_and_narratives_per_route_and_platform():
    traces = [
        steps.PostTrace("n1", "p1", "link", "x.com", AT, article_id="a1"),
        steps.PostTrace("n2", "p1", "link", "x.com", AT, article_id="a1"),
        steps.PostTrace("n1", "p2", "semantic", "tiktok", AT, 0.9, "states", 0.9),
        steps.PostTrace("n1", "p3", "semantic", "x.com", AT, 0.8, "unrelated", 0.1),
        steps.PostTrace("n2", "p3", "semantic", "x.com", AT, 0.7, None, None),
    ]
    assignments = [
        _assignment("n1", "p2", "states", 0.9),
        _assignment("n1", "p3", "unrelated", 0.1, decisions=2),
        _assignment("n2", "p3", None, None),
    ]

    summary = steps.summarise(
        traces,
        assignments,
        narratives=3,
        articles=4,
        articles_with_permalink=1,
        k=10,
        elapsed_s=1.0,
    )

    assert (summary.link.rows, summary.link.posts, summary.link.narratives) == (
        2,
        1,
        2,
    )
    assert summary.link.platforms == {"x.com": 1}
    assert (
        summary.semantic.posts,
        summary.semantic.narratives,
        summary.semantic.platforms,
    ) == (2, 2, {"tiktok": 1, "x.com": 1})
    assert (summary.semantic_states.posts, summary.semantic_states.platforms) == (
        1,
        {"tiktok": 1},
    )
    assert (summary.decisions, summary.decisions_unanswered) == (4, 1)

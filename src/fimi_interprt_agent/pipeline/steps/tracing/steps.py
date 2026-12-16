"""Tracing of narratives to posts: links, nearest posts, rows and figures."""

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit

from attrs import frozen
from pydantic import Field, PositiveInt

from nuikit.config import Schema

from fimi_interprt_agent.pipeline.models.stores.base import (
    LinkingPost,
    NearPost,
    link_key,
)
from fimi_interprt_agent.pipeline.steps.support import steps as support_steps
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Assignment,
    Candidate,
    NarrativeStatus,
    ReadConfig,
    Unit,
    Verdict,
)

type Route = Literal["link", "semantic"]

# Host prefixes that serve the same page as the bare host.
_HOST_PREFIXES = ("www.", "m.", "amp.")
_TRACKING_PREFIXES = ("utm_", "at_")
_TRACKING_PARAMS = frozenset(
    {
        "_ga",
        "dclid",
        "fbclid",
        "gbraid",
        "gclid",
        "igshid",
        "mc_cid",
        "mc_eid",
        "msclkid",
        "ref_src",
        "wbraid",
        "xtor",
        "yclid",
    }
)


class TraceConfig(Schema):
    """Which narratives are traced and how many posts the semantic route reads."""

    k: PositiveInt = Field(
        default=300,
        description="chunk vectors nearest each narrative's sentence; System 1 "
        "reads their posts, each once, so at most k",
    )
    platforms_exclude: list[str] = Field(
        default=["news"], description="platforms whose messages neither route returns"
    )
    statuses: list[NarrativeStatus] = Field(
        default=["selected"],
        description="selected|review|redundant|unsupported: narratives of run_dir "
        "traced",
    )


@frozen
class PostTrace:
    """A post that relates to a narrative, and the route that found it.

    A `link` row names the article the post links to; a `semantic` row has the
    post's similarity to the narrative and System 1's verdict, None when it gave
    none.
    """

    narrative_id: str
    message_id: str
    route: Route
    platform: str
    posted_at: datetime | None
    similarity: float | None = None
    verdict: Verdict | None = None
    states: float | None = None
    article_id: str | None = None


@frozen
class RouteFigures:
    """Rows of one route, the posts and narratives in them, and posts per platform."""

    rows: int
    posts: int
    narratives: int
    platforms: Mapping[str, int]


@frozen
class TraceSummary:
    """Figures of a trace run.

    `semantic` counts every post System 1 read, `semantic_states` those it says
    state their narrative. `articles` counts the traced narratives' supporting
    articles, `articles_with_permalink` those the store gave a permalink.
    """

    narratives: int
    articles: int
    articles_with_permalink: int
    k: int
    link: RouteFigures
    semantic: RouteFigures
    semantic_states: RouteFigures
    decisions: int
    decisions_unanswered: int
    elapsed_s: float


def normalise_url(url: str) -> str | None:
    """Return the form of `url` that two links to one page share; None: no host.

    The scheme and any user go (http and https serve the same page), the host
    and port are lowercase without a leading `www.`, `m.` or `amp.`, the path
    loses its trailing slashes, tracking parameters (`utm_*`, `fbclid`, `xtor`,
    ...) and the fragment go, and the other parameters are sorted.
    """
    text = url.strip()
    parts = urlsplit(text if "://" in text else f"//{text}")
    host = parts.netloc.rsplit("@", 1)[-1].lower()
    if not host:
        return None
    for prefix in _HOST_PREFIXES:
        if host.startswith(prefix):
            host = host.removeprefix(prefix)
            break
    params = sorted(
        (name, value)
        for name, value in parse_qsl(parts.query, keep_blank_values=True)
        if not _tracking(name)
    )
    query = f"?{urlencode(params)}" if params else ""
    return f"{host}{parts.path.rstrip('/')}{query}"


def _tracking(name: str) -> bool:
    lowered = name.lower()
    return lowered in _TRACKING_PARAMS or lowered.startswith(_TRACKING_PREFIXES)


def articles_of(supporting: Mapping[str, Sequence[str]]) -> list[str]:
    """Return every supporting article once, in the order they first appear."""
    return list(dict.fromkeys(a for ids in supporting.values() for a in ids))


def link_keys(permalinks: Mapping[str, str]) -> set[str]:
    """Return the keys the store is asked for: those of the articles' permalinks."""
    return {link_key(url) for url in permalinks.values()}


def link_traces(
    supporting: Mapping[str, Sequence[str]],
    *,
    permalinks: Mapping[str, str],
    links: Sequence[LinkingPost],
) -> list[PostTrace]:
    """Return a row per narrative, post and article the post links to.

    A post links to an article when one of its links and the article's permalink
    normalise alike; `links` may hold more, which are dropped. Rows follow the
    narratives' order, then the post's id and the article's.
    """
    articles_at: dict[str, list[str]] = {}
    for article, url in permalinks.items():
        key = normalise_url(url)
        if key is not None:
            articles_at.setdefault(key, []).append(article)
    narratives_of: dict[str, list[str]] = {}
    for narrative, articles in supporting.items():
        for article in dict.fromkeys(articles):
            narratives_of.setdefault(article, []).append(narrative)
    found: dict[tuple[str, str, str], PostTrace] = {}
    for link in links:
        key = normalise_url(link.url)
        for article in articles_at.get(key, []) if key is not None else []:
            for narrative in narratives_of.get(article, []):
                found.setdefault(
                    (narrative, link.message_id, article),
                    PostTrace(
                        narrative_id=narrative,
                        message_id=link.message_id,
                        route="link",
                        platform=link.platform,
                        posted_at=link.posted_at,
                        article_id=article,
                    ),
                )
    order = {n: i for i, n in enumerate(supporting)}
    return [found[k] for k in sorted(found, key=lambda k: (order[k[0]], k[1], k[2]))]


def nearest_posts(found: Sequence[NearPost]) -> list[NearPost]:
    """Return each message of `found` once, as its nearest chunk, nearest first."""
    best: dict[str, NearPost] = {}
    for post in found:
        if post.message_id not in best or post.similarity > (
            best[post.message_id].similarity
        ):
            best[post.message_id] = post
    return sorted(best.values(), key=lambda p: (-p.similarity, p.message_id))


def semantic_groups(
    candidates: Sequence[Candidate],
    *,
    nearest: Mapping[str, Sequence[NearPost]],
    texts: Mapping[str, str],
) -> list[tuple[list[Candidate], list[Unit]]]:
    """Return one group per post with a text: it and the narratives it is near."""
    pairs = [
        (narrative, post.message_id)
        for narrative, posts in nearest.items()
        for post in posts
        if post.message_id in texts
    ]
    return support_steps.pair_groups(pairs, candidates)


def estimate_decisions(
    groups: Sequence[tuple[Sequence[Candidate], Sequence[Unit]]],
    texts: Mapping[str, str],
    *,
    settings: ReadConfig,
) -> int:
    """Return the System 1 decisions of reading each passage of each group's posts."""
    units = [u for _, us in groups for u in us]
    counts = support_steps.passage_counts(units, texts, settings=settings)
    return sum(
        support_steps.estimate_decisions(len(cs), counts[u.representative_id])
        for cs, us in groups
        for u in us
    )


def semantic_traces(
    nearest: Mapping[str, Sequence[NearPost]], assignments: Sequence[Assignment]
) -> list[PostTrace]:
    """Return a row per narrative and near post, nearest first, with its verdict."""
    by_pair = {(a.narrative_id, a.representative_id): a for a in assignments}
    rows = []
    for narrative, posts in nearest.items():
        for post in posts:
            found = by_pair.get((narrative, post.message_id))
            rows.append(
                PostTrace(
                    narrative_id=narrative,
                    message_id=post.message_id,
                    route="semantic",
                    platform=post.platform,
                    posted_at=post.posted_at,
                    similarity=post.similarity,
                    verdict=None if found is None else found.verdict,
                    states=None if found is None else found.states,
                )
            )
    return rows


def _route_figures(traces: Collection[PostTrace]) -> RouteFigures:
    """Return the figures of `traces`; a post counts once per platform."""
    platform_of = {t.message_id: t.platform for t in traces}
    platforms = Counter(platform_of.values())
    return RouteFigures(
        rows=len(traces),
        posts=len(platform_of),
        narratives=len({t.narrative_id for t in traces}),
        platforms=dict(platforms.most_common()),
    )


def summarise(
    traces: Sequence[PostTrace],
    assignments: Sequence[Assignment],
    *,
    narratives: int,
    articles: int,
    articles_with_permalink: int,
    k: int,
    elapsed_s: float,
) -> TraceSummary:
    """Return the figures of a trace run."""
    semantic = [t for t in traces if t.route == "semantic"]
    return TraceSummary(
        narratives=narratives,
        articles=articles,
        articles_with_permalink=articles_with_permalink,
        k=k,
        link=_route_figures([t for t in traces if t.route == "link"]),
        semantic=_route_figures(semantic),
        semantic_states=_route_figures([t for t in semantic if t.verdict == "states"]),
        decisions=sum(a.decisions for a in assignments),
        decisions_unanswered=sum(a.status != "answered" for a in assignments),
        elapsed_s=elapsed_s,
    )

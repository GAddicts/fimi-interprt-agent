"""Naming rules: scopes, the texts a proposal shows, its requests and its replies."""

import numpy as np
import pytest

from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    WriteRequest,
    Written,
)
from fimi_interprt_agent.pipeline.steps.naming import steps
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    NamingConfig,
    Placements,
    Prompt,
    ScopeCluster,
)
from fimi_interprt_agent.pipeline.steps.sampling.families import Family
from fimi_interprt_agent.pipeline.steps.support.steps import Unit

SETTINGS = NamingConfig(sample_size=4, candidates_per_cluster=2)
PLACEMENTS = Placements(topics={"a": "t1", "b": "t1"}, on_topic=frozenset({"r1"}))
FAMILIES = (Family("r1", ("r1", "m1")), Family("r2", ("r2",)))


def _cluster(n: int, reading: tuple[str, ...] = ()) -> ScopeCluster:
    units = tuple(Unit(f"u{i}", (f"u{i}",), "c") for i in range(n))
    return ScopeCluster("c", units, reading, members=n)


def test_with_placements_a_cluster_is_scoped_by_its_topic_or_dropped():
    assert steps.scope_of("a", PLACEMENTS) == "t1"
    assert steps.scope_of("z", PLACEMENTS) is None
    assert steps.scope_of("z", None) == "z"


def test_with_placements_only_on_topic_families_are_read():
    found = steps.units_in_scope(
        "a",
        FAMILIES,
        placements=PLACEMENTS,
        max_members=100,
        rng=np.random.default_rng(0),
    )

    assert found == (Unit("r1", ("r1", "m1"), "a"),)


def test_without_placements_every_family_is_read():
    found = steps.units_in_scope(
        "a", FAMILIES, placements=None, max_members=100, rng=np.random.default_rng(0)
    )

    assert [u.representative_id for u in found] == ["r1", "r2"]


def test_beyond_max_members_whole_families_are_drawn_while_they_fit():
    families = tuple(Family(f"r{i}", (f"r{i}", f"m{i}")) for i in range(10))

    found = steps.units_in_scope(
        "a", families, placements=None, max_members=7, rng=np.random.default_rng(1)
    )

    assert len(found) == 3
    assert sum(len(u.members) for u in found) == 6


def test_first_round_shows_half_reading_set_then_random_members():
    cluster = _cluster(10, reading=("u7", "u3", "u5"))

    shown = steps.shown_texts(
        cluster,
        round_number=1,
        supported=frozenset(),
        settings=SETTINGS,
        rng=np.random.default_rng(0),
    )

    assert shown[:2] == ["u7", "u3"]
    assert len(set(shown)) == 4


def test_later_rounds_show_only_families_no_candidate_supports():
    cluster = _cluster(6)
    supported = frozenset({"u0", "u1", "u2", "u3"})

    shown = steps.shown_texts(
        cluster,
        round_number=2,
        supported=supported,
        settings=SETTINGS,
        rng=np.random.default_rng(0),
    )

    assert sorted(shown) == ["u4", "u5"]
    assert steps.uncovered(cluster, supported) == 2


def test_excerpt_cuts_at_a_paragraph_within_excerpt_chars():
    settings = NamingConfig(excerpt_chars=10)

    assert steps.excerpt("first one\n\nsecond", settings=settings) == "first one"


def test_propose_request_numbers_the_texts_and_says_how_many_claims():
    request = steps.propose_request(
        Prompt("propose", "sys", "v"), ["a", "b"], settings=SETTINGS
    )

    assert '<text n="2">\nb\n</text>' in request.user
    assert "at most 2 claims" in request.user


def test_claims_are_stripped_empty_ones_dropped_and_capped():
    written = Written({"narratives": [" one ", "", "two", "three"]}, 1, 1)

    assert steps.claims_of(written, settings=SETTINGS) == ["one", "two"]


def test_no_claims_is_a_valid_reply():
    assert steps.claims_of(Written({"narratives": []}, 1, 1), settings=SETTINGS) == []


def test_a_reply_without_a_list_of_claims_fails():
    with pytest.raises(WriteFailed, match="no list of sentences"):
        steps.claims_of(Written({"narrative": "x"}, 1, 1), settings=SETTINGS)


def test_length_retry_lists_only_the_claims_off_length():
    request = WriteRequest("sys", "user", {})
    claims = ["Bread prices rose by a fifth.", "Too short."]

    again = steps.length_retry_request(request, claims, settings=SETTINGS)

    assert again is not None
    assert '"Too short." has 2 words' in again.user
    assert "Bread prices" not in again.user
    assert steps.length_retry_request(request, claims[:1], settings=SETTINGS) is None


def test_attribution_retry_names_the_wording_found():
    phrases = steps.parse_phrases("propaganda\n")
    request = WriteRequest("sys", "user", {})

    again = steps.attribution_retry_request(
        request, ["Propaganda says bread is dear."], phrases
    )

    assert again is not None
    assert 'contains "Propaganda"' in again.user
    assert steps.attribution_retry_request(request, ["Bread is dear."], phrases) is None

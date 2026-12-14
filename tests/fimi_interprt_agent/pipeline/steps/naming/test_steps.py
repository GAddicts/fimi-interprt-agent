"""Naming rules: scopes, the texts a proposal shows, its requests and its replies."""

import numpy as np
import pytest

from nuikit.errors import ConfigError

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
    Scope,
    ScopeCluster,
)
from fimi_interprt_agent.pipeline.steps.sampling.families import Family
from fimi_interprt_agent.pipeline.steps.support.steps import (
    Assignment,
    Candidate,
    Confirmation,
    SupportConfig,
    Unit,
    Verdict,
)

SETTINGS = NamingConfig(sample_size=4, candidates_per_cluster=2)
PROMPTS = steps.Prompts(propose=Prompt("propose", "sys", "v1"), attribution=())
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
    assert "at most 2 interpretations or statements" in request.user
    assert "at most 2 event reports under `events`" in request.user


def test_a_reply_gives_its_narratives_then_its_events_each_capped():
    written = Written(
        {"narratives": ["n1", "n2", "n3"], "events": ["e1", " ", "e2", "e3"]}, 1, 1
    )

    found = steps.claims_of(
        written, settings=NamingConfig(candidates_per_cluster=2, events_per_cluster=1)
    )

    assert found == ["n1", "n2", "e1"]


def test_a_reply_whose_events_are_no_list_fails():
    with pytest.raises(WriteFailed, match="events"):
        steps.claims_of(
            Written({"narratives": [], "events": "e1"}, 1, 1), settings=SETTINGS
        )


def test_the_kind_is_the_likeliest_and_unknown_without_an_answer():
    found = steps.kind_of({"framing": 0.2, "statement": 0.7, "event": 0.1})

    assert (found.kind, found.probability) == ("statement", 0.7)
    assert steps.kind_of(None) == steps.KindAnswer("unknown", None)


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


CENTROIDS = {
    "a": np.array([1.0, 0.0]),
    "b": np.array([0.9, 0.1]),
    "c": np.array([0.0, 1.0]),
}


def test_nearest_clusters_keep_the_k_most_similar_others():
    assert steps.nearest_clusters(CENTROIDS, 1) == {
        "a": ("b",),
        "b": ("a",),
        "c": ("b",),
    }


def test_nearest_clusters_at_or_above_all_others_keep_them_all_by_similarity():
    assert steps.nearest_clusters(CENTROIDS, 2)["c"] == ("b", "a")
    assert steps.nearest_clusters(CENTROIDS, 5)["c"] == ("b", "a")


def test_nearest_clusters_without_a_limit_leave_every_cluster_the_whole_scope():
    assert steps.nearest_clusters(CENTROIDS, None) == dict.fromkeys("abc")


def _scope_of_three(neighbours) -> Scope:
    clusters = tuple(
        ScopeCluster(
            cid,
            tuple(Unit(f"{cid}{i}", (f"{cid}{i}",), cid) for i in range(size)),
            (),
            members=size,
            neighbours=neighbours[cid],
        )
        for cid, size in (("a", 4), ("b", 2), ("c", 1))
    )
    return Scope("t", clusters, unclustered=(Unit("u0", ("u0",)),))


def test_the_estimate_counts_stage_a_by_neighbourhood_and_bounds_the_rest():
    scope = _scope_of_three({"a": ("b",), "b": ("a",), "c": ("b",)})
    counts = {u.representative_id: 1 for u in (*scope.units, *scope.unclustered)}
    naming = NamingConfig(candidates_per_cluster=2, events_per_cluster=0, rounds=1)

    found = steps.estimate(
        scope, counts, naming=naming, support=SupportConfig(min_gain=2)
    )

    # Neighbourhoods of 6, 6 and 3 texts; the cover picks at most 7 // 2 = 3 of 6.
    assert (found.stage_a, found.stage_b, found.unclustered) == (2 * 15, 3 * 4, 3)


def test_without_neighbourhoods_the_estimate_has_no_stage_b():
    scope = _scope_of_three(dict.fromkeys("abc"))
    counts = {u.representative_id: 1 for u in (*scope.units, *scope.unclustered)}

    found = steps.estimate(
        scope, counts, naming=NamingConfig(rounds=1), support=SupportConfig()
    )

    # Three narratives and two events per cluster, each against all 7 texts.
    assert (found.stage_a, found.stage_b) == (3 * 5 * 7, 0)


def test_the_estimate_expects_a_share_of_candidates_picked_below_the_bound():
    scope = _scope_of_three({"a": ("b",), "b": ("a",), "c": ("b",)})
    counts = {u.representative_id: 1 for u in (*scope.units, *scope.unclustered)}
    naming = NamingConfig(candidates_per_cluster=2, events_per_cluster=0, rounds=1)
    support = SupportConfig(min_gain=1, expected_pick_share=0.5)

    found = steps.estimate(scope, counts, naming=naming, support=support)

    # Six candidates, three expected picked, each against 7 minus a mean
    # neighbourhood of 5 texts; the bound picks all six against 7 minus 3.
    assert (found.stage_b_expected, found.stage_b) == (3 * 2, 6 * 4)
    assert (found.unclustered_expected, found.unclustered) == (3, 6)


def test_a_run_within_the_limit_on_expected_figures_passes_above_the_upper_bound():
    within = steps.Estimate(5, 60, 60, stage_b_expected=3, unclustered_expected=2)

    steps.check_estimate(within, settings=SupportConfig(max_decisions=10))


def test_a_run_is_refused_when_stage_a_and_the_expected_figures_exceed_the_limit():
    above = steps.Estimate(5, 60, 0, stage_b_expected=6)

    with pytest.raises(ConfigError, match=r"stage A 5.*stage B 6 expected, at most 60"):
        steps.check_estimate(above, settings=SupportConfig(max_decisions=10))


def test_confirmed_cover_counts_by_cluster_only_confirmed_support_of_selected_ones():
    confirmations = [
        Confirmation("s", "a1", "answered", "states", 1, 1),
        Confirmation("s", "a2", "answered", "unrelated", 1, 1),
        Confirmation("s", "x1", "answered", "states", 1, 1),
        Confirmation("r", "b1", "answered", "states", 1, 1),
    ]

    cover = steps.confirmed_cover(
        confirmations,
        {"s"},
        members={"a1": ("a1", "a3"), "a2": ("a2",), "x1": ("x1",), "b1": ("b1",)},
        cluster_of={"a1": "a", "a2": "a", "x1": None, "b1": "b"},
    )

    assert cover == {
        "a": steps.ConfirmedCover(families=1, messages=2),
        None: steps.ConfirmedCover(families=1, messages=1),
    }


def _fingerprint(scope: Scope, **changes) -> dict:
    settings = {
        "naming": SETTINGS,
        "support": SupportConfig(),
        "prompts": PROMPTS,
        "writer_model": "w",
        "decider_model": "d",
        "seed": 0,
    }
    return steps.fingerprint(scope, **{**settings, **changes})


def test_a_fingerprint_changes_with_the_clusters_of_its_scope_and_with_settings():
    scope = Scope("t", (_cluster(3),))
    other = ScopeCluster("d", (Unit("v", ("v",), "d"),), (), members=1)
    before = _fingerprint(scope)

    grown = _fingerprint(Scope("t", (_cluster(3), other)))
    more_rounds = _fingerprint(scope, naming=SETTINGS.model_copy(update={"rounds": 3}))
    prompted = _fingerprint(
        scope, prompts=steps.Prompts(Prompt("propose", "new", "v2"), ())
    )

    assert steps.stale_keys(grown, before) == ["clusters", "texts"]
    assert steps.stale_keys(more_rounds, before) == ["naming"]
    assert steps.stale_keys(prompted, before) == ["prompts"]


def test_a_fingerprint_ignores_the_resume_folder_budget_and_confirmation(tmp_path):
    scope = Scope("t", (_cluster(3),))

    changed = _fingerprint(
        scope,
        naming=SETTINGS.model_copy(update={"resume_dir": tmp_path}),
        support=SupportConfig(max_decisions=7, confirm=True),
    )

    assert changed == _fingerprint(scope)


def test_a_fingerprint_changes_with_either_sample_first_setting_once_it_is_on():
    scope = Scope("t", (_cluster(3),))
    tenth = SupportConfig(stage_b_sample_share=0.1)

    found = {
        "tenth": _fingerprint(scope, support=tenth),
        "fifth": _fingerprint(scope, support=SupportConfig(stage_b_sample_share=0.2)),
        "three": _fingerprint(
            scope, support=tenth.model_copy(update={"stage_b_min_sample_support": 3})
        ),
        "off": _fingerprint(scope),
    }

    assert steps.stale_keys(found["tenth"], found["fifth"]) == ["support"]
    assert steps.stale_keys(found["tenth"], found["three"]) == ["support"]
    assert steps.stale_keys(found["tenth"], found["off"]) == ["support"]


def test_while_the_sample_first_rule_is_off_the_fingerprint_leaves_it_out():
    scope = Scope("t", (_cluster(3),))

    changed = _fingerprint(scope, support=SupportConfig(stage_b_min_sample_support=5))

    assert changed == _fingerprint(scope)
    assert "stage_b_sample_share" not in changed["support"]


def _units(n: int) -> list[Unit]:
    return [Unit(f"u{i}", (f"u{i}",), "c") for i in range(n)]


@pytest.mark.parametrize(
    ("count", "share", "size"),
    [
        (2000, 0.1, 200),
        (2001, 0.1, 201),
        (200, 0.1, 100),
        (101, 0.1, 100),
        (100, 0.1, 100),
        (5000, 1.0, 5000),
    ],
)
def test_the_sample_is_the_share_rounded_up_but_at_least_100_texts(count, share, size):
    settings = SupportConfig(stage_b_sample_share=share)

    assert steps.count_sample(count, settings=settings) == size


def test_the_same_seed_draws_the_same_sample_and_the_rest_is_what_it_left():
    settings = SupportConfig(stage_b_sample_share=0.1)
    units = _units(150)

    first = steps.split_sample(units, settings=settings, rng=np.random.default_rng(3))
    again = steps.split_sample(units, settings=settings, rng=np.random.default_rng(3))

    sample, rest = first
    assert first == again
    assert len(sample) == 100
    assert sorted(sample + rest, key=units.index) == units


def test_a_small_candidate_is_asked_in_full_without_drawing():
    rng = np.random.default_rng(3)
    settings = SupportConfig(stage_b_sample_share=0.1)

    found = steps.split_sample(_units(100), settings=settings, rng=rng)

    assert found == (_units(100), [])
    assert rng.random() == np.random.default_rng(3).random()


def _verdict(narrative_id: str, rep: str, verdict: Verdict) -> Assignment:
    return Assignment(narrative_id, rep, "answered", verdict, 1.0, 0.0, None, 1, 1, 1)


def test_a_candidate_goes_on_once_its_sample_reaches_the_least_support():
    rest = {"x": _units(1), "y": _units(1), "z": [], "w": _units(1)}
    sample = [
        _verdict("x", "s1", "states"),
        _verdict("x", "s2", "states"),
        _verdict("y", "s1", "states"),
        _verdict("y", "s2", "disputes"),
        _verdict("z", "s1", "states"),
        _verdict("z", "s2", "states"),
    ]

    found = steps.find_going_on(rest, sample, settings=SupportConfig())

    assert found == ["x"]


def _pairs(groups) -> list[tuple[str, str]]:
    return sorted(
        (c.id, u.representative_id)
        for candidates, units in groups
        for c in candidates
        for u in units
    )


def test_text_groups_put_units_lacked_by_the_same_candidates_together():
    units = _units(4)
    x, y, z = (Candidate(i, i, "t") for i in "xyz")

    found = steps.text_groups([(x, units), (y, units[1:3]), (z, [])])

    assert found == [
        ([x], [units[0], units[3]]),
        ([x, y], [units[1], units[2]]),
    ]


def test_text_groups_cover_every_pair_once_when_each_sample_differs():
    units = _units(300)
    settings = SupportConfig(stage_b_sample_share=0.1)
    lacking = [
        (
            Candidate(f"n{k}", f"n{k}", "t"),
            steps.split_sample(
                units[k * 20 :], settings=settings, rng=np.random.default_rng(k)
            )[0],
        )
        for k in range(5)
    ]

    found = steps.text_groups(lacking)

    assert _pairs(found) == _pairs([([c], us) for c, us in lacking])
    assert len({tuple(c.id for c in cs) for cs, _ in found}) == len(found)
    assert all(sorted(us, key=units.index) == us for _, us in found)


def test_only_scopes_whose_stored_fingerprint_is_equal_are_resumed():
    current = {"a": {"seed": 0}, "b": {"seed": 0}, "c": {"seed": 0}}
    stored = {"a": {"seed": 0}, "b": {"seed": 1}}

    found = steps.plan_resume(current, stored)

    assert found.resumed == {"a"}
    assert dict(found.stale) == {"b": ("seed",)}


def test_estimates_sum_by_stage():
    found = steps.total([steps.Estimate(1, 2, 3, 1, 1), steps.Estimate(4, 5, 6, 2, 3)])

    assert found == steps.Estimate(5, 7, 9, 3, 4)


@pytest.mark.parametrize(
    ("scope_id", "plain"),
    [("economy", True), ("Migration / Security", False), ("..", False)],
)
def test_a_checkpoint_folder_name_is_the_scope_id_only_when_it_is_a_plain_name(
    scope_id, plain
):
    name = steps.checkpoint_name(scope_id)

    assert (name == scope_id) is plain
    assert "/" not in name
    assert not name.startswith(".")


def test_a_model_name_holds_each_kind_and_model_and_leaves_addresses_out():
    config = {
        "kind": "cascade",
        "first": {"kind": "systemone", "model": "m1", "base_url": "http://h:1"},
        "second": {"kind": "anthropic", "model": "m2"},
    }

    assert steps.model_name(config) == "cascade (systemone m1) (anthropic m2)"

"""Items depend only on the run and the seed, skip empty texts, keep outsiders apart."""

import numpy as np

from fimi_interprt_agent.comparison import questions
from fimi_interprt_agent.stored_runs.model import Cluster, Message, StoredRun


def _message(mid: str, text: str = "some text") -> Message:
    return Message(id=mid, text=text, translated_text="", source="", url="", time=None)


def _cluster(cid: str, number: int, members: tuple[str, ...]) -> Cluster:
    return Cluster(
        id=cid,
        number=number,
        narrative=f"narrative {cid}",
        summary="",
        topic_code="",
        subtopic_code="",
        member_ids=members,
        selected_ids=(),
    )


def _run(*, reverse: bool = False) -> StoredRun:
    messages = [_message(f"m{i}") for i in range(12)] + [_message("empty", "")]
    clusters = [
        _cluster("c1", 1, ("m0", "m1", "m2", "m3", "empty")),
        _cluster("c2", 2, ("m4", "m5", "m6", "m7")),
        _cluster("c3", 3, ("m8", "m9", "m10", "m11")),
    ]
    if reverse:
        messages.reverse()
        clusters.reverse()
    return StoredRun(
        run_id="r",
        messages={message.id: message for message in messages},
        clusters=tuple(clusters),
        reviews={},
        taxonomy=(),
        dropped_member_count=0,
    )


def _build(run: StoredRun, seed: int) -> list[questions.Item]:
    return questions.build(
        run,
        n_clusters=2,
        members_per_cluster=3,
        outside_per_cluster=3,
        rng=np.random.default_rng(seed),
    )


def test_build_repeats_for_seed_whatever_the_row_order():
    first = _build(_run(), seed=3)
    second = _build(_run(reverse=True), seed=3)

    assert [item.id for item in first] == [item.id for item in second]


def test_outside_messages_never_belong_to_their_own_cluster():
    run = _run()

    items = questions.build(
        run,
        n_clusters=3,
        members_per_cluster=4,
        outside_per_cluster=8,
        rng=np.random.default_rng(0),
    )

    members = {cluster.id: set(cluster.member_ids) for cluster in run.clusters}
    outside = [item for item in items if item.origin == "outside"]
    assert len(outside) == 24
    assert all(item.message_id not in members[item.cluster_id] for item in outside)


def test_messages_with_empty_text_are_never_asked():
    items = questions.build(
        _run(),
        n_clusters=3,
        members_per_cluster=10,
        outside_per_cluster=10,
        rng=np.random.default_rng(0),
    )

    assert "empty" not in {item.message_id for item in items}
    assert sum(item.origin == "member" for item in items) == 12


def test_items_run_by_cluster_number_with_members_first():
    items = _build(_run(), seed=0)

    keys = [(item.cluster_id, item.origin) for item in items]
    assert keys == sorted(keys)


def test_question_quotes_narrative_and_offers_three_answers():
    question = questions.states_question("the claim")

    assert '"the claim"' in question.instructions
    assert list(question.answers) == ["states", "disputes", "unrelated"]


def test_translated_choice_judges_and_skips_by_the_translated_text():
    run = _run()
    translated = {
        mid: Message(
            id=mid,
            text=message.text,
            translated_text="" if mid in ("m0", "empty") else f"translated {mid}",
            source="",
            url="",
            time=None,
        )
        for mid, message in run.messages.items()
    }
    run = StoredRun(
        run_id="r",
        messages=translated,
        clusters=run.clusters,
        reviews={},
        taxonomy=(),
        dropped_member_count=0,
    )

    items = questions.build(
        run,
        n_clusters=3,
        members_per_cluster=10,
        outside_per_cluster=0,
        text="translated",
        rng=np.random.default_rng(0),
    )

    assert {item.message_id for item in items} == {f"m{i}" for i in range(1, 12)}
    assert all(item.state == f"translated {item.message_id}" for item in items)

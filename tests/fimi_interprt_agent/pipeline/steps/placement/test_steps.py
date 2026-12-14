"""Placement questions list every option; member topics and outcome rules decide."""

import pytest

from fimi_interprt_agent.pipeline.inputs.taxonomies.schema import (
    NoiseCategory,
    Subtopic,
    Taxonomy,
    Topic,
)
from fimi_interprt_agent.pipeline.models.decisions.asking import Answer
from fimi_interprt_agent.pipeline.models.decisions.base import Decision, Question
from fimi_interprt_agent.pipeline.steps.placement import steps
from fimi_interprt_agent.pipeline.steps.placement.steps import (
    Aggregate,
    MessageTopic,
    Placement,
    TopicChoice,
)
from fimi_interprt_agent.pipeline.steps.sampling.families import Family

TAXONOMY = Taxonomy(
    topics=(
        Topic(
            id="mob",
            name="Mobilization",
            definition="coercive recruitment",
            examples="Positive examples: street detentions",
            subtopics=(
                Subtopic(id="tcc", name="TCC", definition="street detentions"),
                Subtopic(id="law", name="Law", definition="the law"),
            ),
        ),
        Topic(id="esc", name="Escalation", definition="escalating Ukraine"),
        Topic(id="war", name="War goals", definition="war goals contested"),
        Topic(id="mol", name="Moldova", definition="spillover to Moldova"),
    ),
    noise=(
        NoiseCategory(id="sports", definition="match reports"),
        NoiseCategory(id="weather", definition="forecasts"),
    ),
)
QUESTION = Question(name="q", instructions="?", answers={"a": "", "b": "", "c": ""})


def _decision(answer: str, a: float, b: float, c: float) -> Decision:
    return Decision(answer, {"a": a, "b": b, "c": c}, 0.0, 0, 0)


def _aggregate(answer: str, confidence: float) -> Aggregate:
    return Aggregate(answer, confidence, share=1.0, means={}, answered=1)


def _row(
    message_id: str, representative_id: str | None = None, **probabilities: float
) -> MessageTopic:
    """Return a member's answer; the probabilities left out are 0."""
    p = {"mob": 0.0, "esc": 0.0, "war": 0.0, "mol": 0.0, "other": 0.0} | probabilities
    topic = max(("mob", "esc", "war", "mol"), key=lambda i: p[i])
    return MessageTopic(
        cluster_id="c",
        message_id=message_id,
        representative_id=representative_id or message_id,
        status="answered",
        probabilities=p,
        topic=topic,
        on_topic=p[topic] >= p["other"],
    )


def test_topic_question_with_examples_gives_them_after_the_definition():
    question = steps.topic_question(TAXONOMY, with_examples=True)

    assert list(question.answers) == ["mob", "esc", "war", "mol", "other"]
    assert question.answers["mob"] == (
        "coercive recruitment\nPositive examples: street detentions"
    )
    assert question.answers["esc"] == "escalating Ukraine"
    assert "match reports" in question.answers["other"]


def test_topic_question_without_examples_gives_definitions_alone():
    question = steps.topic_question(TAXONOMY, with_examples=False)

    assert question.answers["mob"] == "coercive recruitment"


def test_noise_question_offers_every_category_and_none():
    question = steps.noise_question(TAXONOMY)

    assert list(question.answers) == ["sports", "weather", "none"]


def test_subtopic_question_offers_the_topics_subtopics():
    question = steps.subtopic_question(TAXONOMY.topics[0])

    assert dict(question.answers) == {"tcc": "street detentions", "law": "the law"}


def test_subtopic_question_refuses_topic_with_fewer_than_two_subtopics():
    with pytest.raises(ValueError, match="fewer than two subtopics"):
        steps.subtopic_question(TAXONOMY.topics[1])


def test_aggregate_takes_mean_probabilities_and_share_of_own_answers():
    decisions = [
        _decision("a", 0.6, 0.3, 0.1),
        _decision("b", 0.2, 0.7, 0.1),
        _decision("a", 1.0, 0.0, 0.0),
    ]

    result = steps.aggregate(decisions, QUESTION)

    assert result is not None
    assert (result.answer, result.share, result.answered) == ("a", 2 / 3, 3)
    assert result.means["a"] == pytest.approx(0.6)
    assert result.confidence == pytest.approx((0.6 - 1 / 3) / (2 / 3))


def test_aggregate_of_no_answers_is_none():
    assert steps.aggregate([], QUESTION) is None


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (_aggregate("tcc", 0.5), True),
        (_aggregate("tcc", 0.49), False),
        (None, False),
    ],
)
def test_system_one_subtopic_stands_only_at_or_above_cutoff(result, expected):
    assert steps.stands(result, cutoff=0.5) is expected


def test_every_member_of_a_family_takes_its_representatives_answer():
    probabilities = {"mob": 0.1, "esc": 0.6, "war": 0.0, "mol": 0.0, "other": 0.3}
    answers = {
        "m1": Answer("answered", Decision("esc", probabilities, 0.0, 0, 0), "", 0.0),
        "m3": Answer("failed", None, "timeout", 0.0),
    }
    families = (Family("m1", ("m1", "m2")), Family("m3", ("m3",)))

    rows = steps.message_topics("c", families, answers=answers, taxonomy=TAXONOMY)

    assert [(r.message_id, r.representative_id, r.topic, r.on_topic) for r in rows] == [
        ("m1", "m1", "esc", True),
        ("m2", "m1", "esc", True),
        ("m3", "m3", None, False),
    ]
    assert (rows[1].topic_probability, rows[1].other_probability) == (0.6, 0.3)
    assert (rows[2].status, rows[2].topic_probability) == ("failed", None)


def test_member_whose_largest_answer_is_other_is_off_topic_but_keeps_its_topic():
    answers = {
        "m1": Answer(
            "answered",
            Decision(
                "other",
                {"mob": 0.3, "esc": 0.1, "war": 0.0, "mol": 0.0, "other": 0.6},
                0.0,
                0,
                0,
            ),
            "",
            0.0,
        )
    }

    (row,) = steps.message_topics(
        "c", (Family("m1", ("m1",)),), answers=answers, taxonomy=TAXONOMY
    )

    assert (row.topic, row.on_topic) == ("mob", False)


def test_cluster_topic_lead_and_on_topic_count_come_from_all_members():
    messages = [
        _row("m1", mob=0.6, esc=0.2, other=0.2),
        _row("m2", "m1", mob=0.6, esc=0.2, other=0.2),
        _row("m3", mob=0.2, esc=0.5, other=0.3),
        _row("m4", mob=0.0, esc=0.2, other=0.8),
    ]

    choice = steps.choose_topic(messages, TAXONOMY)

    assert choice is not None
    assert (choice.topic, choice.leading[:2], choice.answered) == (
        "mob",
        ("mob", "esc"),
        4,
    )
    assert choice.lead == pytest.approx((0.35 - 0.275) / 0.625)
    assert (choice.on_topic_count, choice.on_topic_share, choice.share) == (
        2,
        0.75,
        0.5,
    )


def test_cluster_topic_leaves_out_members_without_an_answer():
    unanswered = MessageTopic("c", "m2", "m2", "failed", None, None, on_topic=False)

    choice = steps.choose_topic([_row("m1", esc=0.9, other=0.1), unanswered], TAXONOMY)

    assert choice is not None
    assert (choice.topic, choice.answered, choice.on_topic_count) == ("esc", 1, 1)


def test_choose_topic_of_one_topic_taxonomy_has_lead_one():
    taxonomy = Taxonomy(topics=(Topic(id="esc", name="E", definition="d"),))
    row = MessageTopic(
        "c", "m", "m", "answered", {"esc": 0.1, "other": 0.9}, "esc", on_topic=False
    )

    choice = steps.choose_topic([row], taxonomy)

    assert choice is not None
    assert (choice.topic, choice.lead, choice.on_topic_count) == ("esc", 1.0, 0)


def test_choose_topic_without_topic_mass_has_lead_zero_and_first_topic():
    choice = steps.choose_topic([_row("m1", other=1.0)], TAXONOMY)

    assert choice is not None
    assert (choice.topic, choice.lead) == ("mob", 0.0)


def test_choose_topic_of_no_answers_is_none():
    assert steps.choose_topic([], TAXONOMY) is None


def _choice(lead: float = 1.0, on_topic_count: int = 5) -> TopicChoice:
    leading = ("a", "b", "c", "d")
    return TopicChoice("a", lead, 1.0, 1.0, on_topic_count, leading, answered=9)


@pytest.mark.parametrize(("on_topic_count", "expected"), [(4, True), (5, False)])
def test_cluster_is_dropped_only_below_min_on_topic_texts(on_topic_count, expected):
    choice = _choice(on_topic_count=on_topic_count)

    assert steps.is_dropped(choice, min_on_topic_texts=5) is expected


@pytest.mark.parametrize(("lead", "expected"), [(0.5, None), (0.49, ("a", "b", "c"))])
def test_system_two_gets_three_leading_topics_only_below_cutoff(lead, expected):
    assert steps.system_two_topics(_choice(lead), cutoff=0.5) == expected


def test_system_two_is_shown_one_on_topic_text_per_family_surest_first():
    messages = [
        _row("m1", mob=0.6, other=0.4),
        _row("m2", "m1", mob=0.6, other=0.4),
        _row("m3", esc=0.9, other=0.1),
        _row("m4", mob=0.1, other=0.9),
        _row("m5", mob=0.7, other=0.3),
    ]

    shown = steps.system_two_messages(messages, limit=2)

    assert shown == ("m3", "m5")


def test_cluster_request_joins_texts_and_offers_only_the_given_topics():
    state, question = steps.cluster_request(
        ["x", "y"], TAXONOMY, topics=("esc", "mob"), with_examples=False
    )

    assert state == steps.join(["x", "y"])
    assert "one cluster" in question.instructions
    assert dict(question.answers) == {
        "mob": "coercive recruitment",
        "esc": "escalating Ukraine",
    }


@pytest.mark.parametrize(
    ("noise", "expected"),
    [
        (_aggregate("sports", 0.1), ("noise_category", "sports")),
        (_aggregate("none", 0.9), ("other", None)),
        (None, ("other", None)),
    ],
)
def test_drop_names_the_leading_noise_category_else_other(noise, expected):
    assert steps.drop(noise) == expected


def test_join_numbers_each_text_in_its_own_tag():
    assert steps.join(["x", "y"]) == (
        '<message n="1">\nx\n</message>\n\n<message n="2">\ny\n</message>'
    )


def _placement(outcome, topic, two_calls, *, families=3):
    return Placement(
        cluster_id="c",
        outcome=outcome,
        topic=topic,
        subtopic=None,
        noise_category=None,
        confidence=None,
        share=None,
        answered_by=None,
        system_one_topic=None,
        lead=None,
        on_topic_share=None,
        on_topic_count=None,
        system_two_topic=None,
        members_read=3,
        families=families,
        messages=3,
        system_one_calls=3,
        system_two_calls=two_calls,
        input_tokens=10,
        output_tokens=1,
        system_two_input_tokens=0,
        system_two_output_tokens=0,
        elapsed_s=0.0,
    )


def test_summary_counts_outcomes_topics_and_share_by_system_one():
    summary = steps.summarise(
        [
            _placement("placed", "mob", 0),
            _placement("other", None, 1),
            _placement("unsure", None, 0),
        ],
        [],
        read_elapsed_s=0.0,
    )

    assert dict(summary.clusters) == {
        "placed": 1,
        "noise_category": 0,
        "other": 1,
        "unsure": 1,
    }
    assert (dict(summary.topics), summary.system_one_only_share) == ({"mob": 1}, 1 / 3)
    assert (summary.system_one_calls, summary.system_two_calls) == (9, 1)
    assert (summary.on_topic_share, summary.decisions_per_s) == (None, None)


def test_summary_gives_on_topic_share_per_topic_counts_and_decisions_per_second():
    messages = [
        _row("m1", mob=0.9, other=0.1),
        _row("m2", mob=0.8, other=0.2),
        _row("m3", esc=0.6, other=0.4),
        _row("m4", mob=0.1, other=0.9),
    ]

    summary = steps.summarise(
        [_placement("placed", "mob", 0, families=4)], messages, read_elapsed_s=2.0
    )

    assert (summary.on_topic_share, dict(summary.on_topic_messages)) == (
        0.75,
        {"esc": 1, "mob": 2},
    )
    assert (summary.members_read, summary.families, summary.decisions_per_s) == (
        4,
        4,
        2.0,
    )

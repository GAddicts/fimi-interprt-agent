"""Placement questions list every option; aggregation and outcome rules decide."""

import pytest

from fimi_interprt_agent.pipeline.inputs.taxonomies.schema import (
    NoiseCategory,
    Subtopic,
    Taxonomy,
    Topic,
)
from fimi_interprt_agent.pipeline.models.decisions.base import Decision, Question
from fimi_interprt_agent.pipeline.steps.placement import steps
from fimi_interprt_agent.pipeline.steps.placement.steps import Aggregate, Placement

TAXONOMY = Taxonomy(
    topics=(
        Topic(
            id="mob",
            name="Mobilization",
            definition="coercive recruitment",
            subtopics=(
                Subtopic(id="tcc", name="TCC", definition="street detentions"),
                Subtopic(id="law", name="Law", definition="the law"),
            ),
        ),
        Topic(id="esc", name="Escalation", definition="escalating Ukraine"),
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


def test_topic_question_offers_every_topic_and_other_with_noise_as_examples():
    question = steps.topic_question(TAXONOMY)

    assert list(question.answers) == ["mob", "esc", "other"]
    assert question.answers["mob"] == "coercive recruitment"
    assert "match reports" in question.answers["other"]
    assert "forecasts" in question.answers["other"]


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
        (_aggregate("mob", 0.5), True),
        (_aggregate("mob", 0.49), False),
        (_aggregate("other", 0.9), False),
        (None, False),
    ],
)
def test_system_one_stands_only_on_a_topic_at_or_above_cutoff(result, expected):
    assert steps.stands(result, cutoff=0.5) is expected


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


def test_summary_counts_outcomes_topics_and_share_decided_by_system_one():
    def placement(outcome, topic, two_calls):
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
            system_one_confidence=None,
            system_two_topic=None,
            messages=3,
            system_one_calls=3,
            system_two_calls=two_calls,
            input_tokens=10,
            output_tokens=1,
            system_two_input_tokens=0,
            system_two_output_tokens=0,
            elapsed_s=0.0,
        )

    summary = steps.summarise(
        [placement("placed", "mob", 0), placement("other", None, 1)]
    )

    assert dict(summary.clusters) == {
        "placed": 1,
        "noise_category": 0,
        "other": 1,
        "unsure": 0,
    }
    assert (dict(summary.topics), summary.system_one_only_share) == ({"mob": 1}, 0.5)
    assert (summary.system_one_calls, summary.system_two_calls) == (6, 1)

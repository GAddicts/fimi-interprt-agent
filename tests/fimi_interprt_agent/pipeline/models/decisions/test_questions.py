"""The standard question quotes its narrative and offers three answers."""

from fimi_interprt_agent.pipeline.models.decisions import questions


def test_question_quotes_narrative_and_offers_three_answers():
    question = questions.states_question("the claim")

    assert '"the claim"' in question.instructions
    assert list(question.answers) == ["states", "disputes", "unrelated"]

"""The standard questions: whether a text states a narrative, and its kind."""

from fimi_interprt_agent.pipeline.models.decisions import questions


def test_question_quotes_narrative_and_offers_three_answers():
    question = questions.states_question("the claim")

    assert '"the claim"' in question.instructions
    assert list(question.answers) == ["states", "disputes", "unrelated"]


def test_kind_question_offers_framing_statement_and_event():
    question = questions.kind_question()

    assert (question.name, list(question.answers)) == (
        "kind",
        ["framing", "statement", "event"],
    )

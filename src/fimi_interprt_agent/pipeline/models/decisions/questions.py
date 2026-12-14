"""The project's standard closed questions, shared by every domain that asks them."""

from fimi_interprt_agent.pipeline.models.decisions.base import Question


def states_question(narrative: str) -> Question:
    """Return the question whether a text states `narrative`."""
    return Question(
        name="states",
        instructions=f'Does the text state this narrative: "{narrative}"?',
        answers={
            "states": "the text asserts the claim or passes it on without disputing it",
            "disputes": "the text denies or debunks the claim",
            "unrelated": "the text does neither",
        },
    )


def kind_question() -> Question:
    """Return the question what kind of claim a narrative sentence makes.

    The text judged is the sentence itself.
    """
    return Question(
        name="kind",
        instructions="What kind of claim does this sentence make?",
        answers={
            "framing": "it interprets: it gives a cause, blame, responsibility, "
            "motive, evaluation, consequence or prediction, or says what events mean",
            "statement": "it reports that a named person, organisation or "
            "government said, claimed, accused, demanded or denied something",
            "event": "it reports that a specific event happened or that a fact or "
            "figure is the case, without interpreting it",
        },
    )

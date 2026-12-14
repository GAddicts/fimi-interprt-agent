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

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
        instructions="A sentence is given. Decide what kind of claim it is by "
        "its main verb and its subject.",
        answers={
            "statement": "the sentence is about a speech act: its main verb is a "
            "verb of saying (says, claims, accuses, calls, urges, demands, denies, "
            "warns, blames, announces) and its subject is a named person, "
            "organisation or government. Example: 'The minister accuses the "
            "opposition of inciting riots.'",
            "framing": "the sentence itself asserts an interpretation in its own "
            "voice, with no verb of saying: a cause, blame, responsibility, "
            "motive, evaluation, consequence, prediction or what events mean. "
            "Examples: 'The riots are the result of failed immigration policy.' "
            "'The president wants the war to continue.' 'The army cannot win.'",
            "event": "the sentence reports that a specific thing happened or that "
            "a fact or figure is the case, without judging it. Examples: 'A fire "
            "destroyed the town hall on Saturday.' 'Fuel prices rose by a fifth "
            "this month.'",
        },
    )

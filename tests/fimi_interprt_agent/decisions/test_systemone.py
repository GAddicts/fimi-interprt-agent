"""`systemone` decider: request bodies and response parsing follow the wire format."""

import json

import httpx
import pytest

from fimi_interprt_agent.decisions.base import DecisionFailed, Question
from fimi_interprt_agent.decisions.items import systemone

QUESTION = Question(name="q", instructions="Is it?", answers={"yes": "y", "no": "n"})


def _payload(answer: dict) -> dict:
    return {
        "model": "m",
        "answers": {"q": answer},
        "usage": {"input_tokens": 12, "output_tokens": 0},
    }


def test_request_body_names_question_with_its_criteria():
    body = systemone.request_body("text", QUESTION, model="m")

    assert body == {
        "model": "m",
        "state": "text",
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "Is it?",
                "criteria": {"yes": "y", "no": "n"},
            }
        },
    }


def test_response_parses_into_decision_with_own_confidence():
    payload = _payload(
        {
            "type": "choice",
            "choice": "yes",
            "probabilities": {"yes": 0.75, "no": 0.25},
            "confidence": 0.99,
        }
    )

    decision = systemone.parse(payload, QUESTION)

    assert (decision.answer, decision.confidence) == ("yes", 0.5)
    assert (decision.input_tokens, decision.output_tokens) == (12, 0)


def test_response_without_answer_to_question_fails():
    payload = {"answers": {}, "usage": {}}

    with pytest.raises(DecisionFailed, match="no answer to q"):
        systemone.parse(payload, QUESTION)


def test_response_with_answer_outside_question_fails():
    payload = _payload({"choice": "maybe", "probabilities": {"yes": 0.5, "no": 0.5}})

    with pytest.raises(DecisionFailed, match="not one of the allowed answers"):
        systemone.parse(payload, QUESTION)


def test_response_without_probabilities_fails():
    payload = _payload({"choice": "yes"})

    with pytest.raises(DecisionFailed, match="lacks a probability"):
        systemone.parse(payload, QUESTION)


def _decider_answering(handler):
    decider = systemone.SystemoneDecider(
        systemone.SystemoneDeciderConfig(kind="systemone", model="m")
    )
    # The decider makes its client on first use; a test hands it one over a fake.
    decider._client = httpx.Client(
        base_url="http://fake", transport=httpx.MockTransport(handler)
    )
    return decider


def test_decide_posts_body_and_parses_reply():
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)["model"]))
        return httpx.Response(
            200, json=_payload({"choice": "no", "probabilities": {"yes": 0, "no": 1}})
        )

    decision = _decider_answering(handler).decide("text", QUESTION)

    assert (seen, decision.answer) == ([("/v1/systemone", "m")], "no")


def test_decide_on_error_status_fails():
    decider = _decider_answering(lambda request: httpx.Response(503))

    with pytest.raises(DecisionFailed, match="HTTPStatusError"):
        decider.decide("text", QUESTION)


def test_decide_on_transport_error_fails():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(DecisionFailed, match="ConnectError"):
        _decider_answering(handler).decide("text", QUESTION)

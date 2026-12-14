"""`systemone` decider: request bodies and response parsing follow vLLM's wire format.

The payloads were recorded from vLLM 0.35.0 serving `baselabs/elephant-1`, over a
made-up sentence.
"""

import json

import httpx
import pytest

from fimi_interprt_agent.pipeline.models.decisions.base import DecisionFailed, Question
from fimi_interprt_agent.pipeline.models.decisions.items import systemone

# conventions: STY-8 - the recorded request is a Ukrainian sentence, kept as sent.
STATE = "Міська рада оголосила, що новий міст через річку відкриють навесні."
INSTRUCTIONS = (
    'Does the message state this narrative: "The city is opening a new bridge"?'
)
QUESTION = Question(
    name="narrative",
    instructions=INSTRUCTIONS,
    answers={
        "states": "the message asserts the narrative",
        "disputes": "the message denies or argues against the narrative",
        "unrelated": "the message neither asserts nor denies the narrative",
    },
)
THREE = [
    QUESTION,
    Question(name="narrative", instructions="other", answers=QUESTION.answers),
    QUESTION,
]
RECORDED_REQUEST = {
    "model": "baselabs/elephant-1",
    "state": STATE,
    "questions": {
        "narrative": {
            "type": "choice",
            "instructions": INSTRUCTIONS,
            "criteria": {
                "states": "the message asserts the narrative",
                "disputes": "the message denies or argues against the narrative",
                "unrelated": "the message neither asserts nor denies the narrative",
            },
        }
    },
}
RECORDED_REPLY = {
    "id": "decision-98061bf588307ac1",
    "object": "structured_decision",
    "created": 1797201003,
    "model": "baselabs/elephant-1",
    "answers": {
        "narrative": {
            "type": "choice",
            "choice": "states",
            "probabilities": {
                "states": 0.99164402873082,
                "disputes": 0.0021562904086840366,
                "unrelated": 0.006199680860495909,
            },
            "confidence": 0.875025791443243,
        }
    },
    "usage": {"input_tokens": 146, "output_tokens": 1},
    "diagnostics": {
        "narrative": {"label_mass": 0.8823990929115625, "argmax_is_label": True}
    },
    "joint": None,
}
RECORDED_TOO_LONG = {
    "error": {
        "message": (
            "question 'narrative': the prompt has 33124 tokens, which with the answer"
            " token exceeds max_model_len=16384; nothing is truncated"
        ),
        "type": "BadRequestError",
        "param": None,
        "code": 400,
    }
}


def _payload(answer: dict) -> dict:
    return {
        "answers": {"narrative": answer},
        "usage": {"input_tokens": 12, "output_tokens": 1},
    }


def test_request_body_puts_question_text_in_question_instructions():
    body = systemone.request_body(STATE, QUESTION, model="baselabs/elephant-1")

    assert body == RECORDED_REQUEST


def test_recorded_reply_parses_into_decision_with_own_confidence():
    decision = systemone.parse(RECORDED_REPLY, QUESTION)

    assert (decision.answer, decision.input_tokens, decision.output_tokens) == (
        "states",
        146,
        1,
    )
    assert decision.confidence == pytest.approx(
        (0.99164402873082 - 1 / 3) / (2 / 3), rel=1e-6
    )


def test_response_without_answer_to_question_fails():
    payload = {"answers": {}, "usage": {}}

    with pytest.raises(DecisionFailed, match="no answer to narrative"):
        systemone.parse(payload, QUESTION)


def test_response_with_answer_outside_question_fails():
    payload = _payload(
        {
            "choice": "maybe",
            "probabilities": {"states": 0.5, "disputes": 0.5, "unrelated": 0},
        }
    )

    with pytest.raises(DecisionFailed, match="not one of the allowed answers"):
        systemone.parse(payload, QUESTION)


def test_response_without_probabilities_fails():
    payload = _payload({"choice": "states"})

    with pytest.raises(DecisionFailed, match="lacks a probability"):
        systemone.parse(payload, QUESTION)


def _decider_answering(handler, pauses=None, *, first_question_alone=False):
    decider = systemone.SystemoneDecider(
        systemone.SystemoneDeciderConfig(
            kind="systemone", model="m", first_question_alone=first_question_alone
        )
    )
    # The decider makes its client on first use; a test hands it one over a fake.
    decider._client = httpx.Client(
        base_url="http://fake", transport=httpx.MockTransport(handler)
    )
    # A test never waits: each pause is kept instead.
    decider._sleep = (pauses if pauses is not None else []).append
    return decider


def test_decide_posts_body_and_parses_reply():
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)["model"]))
        return httpx.Response(200, json=RECORDED_REPLY)

    decision = _decider_answering(handler).decide(STATE, QUESTION)

    assert (seen, decision.answer) == ([("/v1/systemone", "m")], "states")


def test_decide_on_error_reply_fails_with_server_reason():
    decider = _decider_answering(
        lambda request: httpx.Response(400, json=RECORDED_TOO_LONG)
    )

    with pytest.raises(
        DecisionFailed, match="HTTP 400: question 'narrative': the prompt has"
    ):
        decider.decide(STATE, QUESTION)


def test_decide_on_error_without_json_fails_with_raw_body():
    decider = _decider_answering(
        lambda request: httpx.Response(503, text="upstream down")
    )

    with pytest.raises(DecisionFailed, match="HTTP 503: upstream down"):
        decider.decide(STATE, QUESTION)


def test_decide_on_transport_error_fails():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(DecisionFailed, match="ConnectError"):
        _decider_answering(handler).decide(STATE, QUESTION)


def test_a_transient_failure_is_retried_after_growing_pauses():
    replies = iter(
        [
            httpx.ConnectError("refused"),
            httpx.ReadTimeout("slow"),
            httpx.Response(503, text="busy"),
            httpx.Response(200, json=RECORDED_REPLY),
        ]
    )
    pauses = []

    def handler(request):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    decision = _decider_answering(handler, pauses).decide(STATE, QUESTION)

    assert decision.answer == "states"
    assert pauses == [4.0, 8.0, 16.0]


def test_a_transient_failure_after_every_retry_fails_with_its_reason():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(502, text="bad gateway")

    with pytest.raises(DecisionFailed, match="HTTP 502"):
        _decider_answering(handler).decide(STATE, QUESTION)
    assert len(calls) == 5


def test_a_client_error_reply_is_not_retried():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(400, json=RECORDED_TOO_LONG)

    with pytest.raises(DecisionFailed, match="HTTP 400"):
        _decider_answering(handler).decide(STATE, QUESTION)
    assert len(calls) == 1


def test_decide_all_asks_every_question_in_one_call_keyed_by_position():
    bodies = []
    second = Question(name="narrative", instructions="other", answers=QUESTION.answers)

    def handler(request):
        bodies.append(json.loads(request.content))
        entry = RECORDED_REPLY["answers"]["narrative"]
        return httpx.Response(
            200,
            json={
                "answers": {"q0": entry, "q1": {**entry, "choice": "unrelated"}},
                "usage": {"input_tokens": 5, "output_tokens": 2},
            },
        )

    decisions = _decider_answering(handler).decide_all(STATE, [QUESTION, second])

    assert bodies == [systemone.batch_body(STATE, [QUESTION, second], model="m")]
    assert list(bodies[0]["questions"]) == ["q0", "q1"]
    assert bodies[0]["questions"]["q1"]["instructions"] == "other"
    assert [d.answer for d in decisions] == ["states", "unrelated"]
    assert [(d.input_tokens, d.output_tokens) for d in decisions] == [(3, 1), (2, 1)]


def _answering_each_by_its_instructions(bodies):
    """Return a handler that keeps each body and answers `unrelated` to `other`."""

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        entry = RECORDED_REPLY["answers"]["narrative"]
        answers = {
            key: {
                **entry,
                "choice": "unrelated" if q["instructions"] == "other" else "states",
            }
            for key, q in body["questions"].items()
        }
        usage = {"input_tokens": 10 * len(answers), "output_tokens": len(answers)}
        return httpx.Response(200, json={"answers": answers, "usage": usage})

    return handler


def test_first_question_alone_asks_it_then_the_other_two_in_one_call():
    bodies = []
    decider = _decider_answering(
        _answering_each_by_its_instructions(bodies), first_question_alone=True
    )

    decisions = decider.decide_all(STATE, THREE)

    assert bodies == [
        systemone.batch_body(STATE, THREE[:1], model="m"),
        systemone.batch_body(STATE, THREE[1:], model="m"),
    ]
    assert [d.answer for d in decisions] == ["states", "unrelated", "states"]
    assert [(d.input_tokens, d.output_tokens) for d in decisions] == [
        (10, 1),
        (10, 1),
        (10, 1),
    ]


def test_first_question_alone_asks_a_batch_of_one_in_one_call():
    bodies = []
    decider = _decider_answering(
        _answering_each_by_its_instructions(bodies), first_question_alone=True
    )

    decisions = decider.decide_all(STATE, THREE[:1])

    assert bodies == [systemone.batch_body(STATE, THREE[:1], model="m")]
    assert [d.answer for d in decisions] == ["states"]


def test_first_question_alone_fails_the_batch_when_the_second_call_fails():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return _answering_each_by_its_instructions([])(request)
        return httpx.Response(400, json=RECORDED_TOO_LONG)

    decider = _decider_answering(handler, first_question_alone=True)

    with pytest.raises(DecisionFailed, match="HTTP 400"):
        decider.decide_all(STATE, THREE)
    assert len(calls) == 2


def test_first_question_alone_asks_no_more_when_the_first_call_fails():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(400, json=RECORDED_TOO_LONG)

    decider = _decider_answering(handler, first_question_alone=True)

    with pytest.raises(DecisionFailed, match="HTTP 400"):
        decider.decide_all(STATE, THREE)
    assert len(calls) == 1

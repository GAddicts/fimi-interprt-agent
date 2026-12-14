"""`systemone` decider: a decision model behind vLLM's /v1/systemone endpoint.

The wire format is checked against vLLM 0.35.0 serving `baselabs/elephant-1`
(deploy/serve_decision_model.sh).
"""

import threading
from collections.abc import Mapping
from typing import Any

import httpx
from attrs import define, evolve, field
from pydantic import PositiveFloat

from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    DeciderFactory,
    Decision,
    DecisionFailed,
    Question,
    confidence_of,
)


class SystemoneDeciderConfig(DeciderConfig):
    """Settings of the `systemone` decider."""

    base_url: str = "http://localhost:8000"
    model: str
    timeout_s: PositiveFloat = 30.0


def request_body(state: str, question: Question, *, model: str) -> dict[str, Any]:
    """Return the JSON body that asks `model` one choice question about `state`."""
    return {
        "model": model,
        "state": state,
        "questions": {
            question.name: {
                "type": "choice",
                "instructions": question.instructions,
                "criteria": dict(question.answers),
            }
        },
    }


def parse(payload: Any, question: Question) -> Decision:
    """Turn a response payload into a decision; the server's confidence is ignored.

    Raises:
        DecisionFailed: The answer is missing, outside the question's answers, or
            lacks a probability for some answer.
    """
    answers = payload.get("answers") if isinstance(payload, Mapping) else None
    entry = answers.get(question.name) if isinstance(answers, Mapping) else None
    if not isinstance(entry, Mapping):
        raise DecisionFailed(f"no answer to {question.name} in the reply")
    choice = entry.get("choice")
    if not isinstance(choice, str) or choice not in question.answers:
        raise DecisionFailed(f"answer {choice!r} is not one of the allowed answers")
    probabilities = _probabilities(entry.get("probabilities"), question)
    usage = payload.get("usage")
    usage = usage if isinstance(usage, Mapping) else {}
    return Decision(
        answer=choice,
        probabilities=probabilities,
        confidence=confidence_of(probabilities),
        input_tokens=int(usage.get("input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
    )


def error_message(response: httpx.Response) -> str:
    """Return the server's reason for an error reply, else the start of its body."""
    try:
        error = response.json().get("error")
    except ValueError, AttributeError:
        error = None
    message = error.get("message") if isinstance(error, Mapping) else None
    return message if isinstance(message, str) else response.text[:200]


def _probabilities(raw: object, question: Question) -> dict[str, float]:
    if not isinstance(raw, Mapping) or set(raw) != set(question.answers):
        raise DecisionFailed("the reply lacks a probability for every allowed answer")
    values = {name: raw[name] for name in question.answers}
    if not all(isinstance(v, int | float) and v >= 0 for v in values.values()):
        raise DecisionFailed("the reply has a probability that is not a number >= 0")
    total = sum(values.values())
    if total <= 0:
        raise DecisionFailed("every probability in the reply is zero")
    return {name: value / total for name, value in values.items()}


@DeciderFactory.register("systemone")  # Outermost: attrs replaces the class below it.
@define
class SystemoneDecider(Decider[SystemoneDeciderConfig]):
    """Decider that asks a System 1 decision model over HTTP, one question per call."""

    _client: httpx.Client | None = field(init=False, default=None)
    _lock: threading.Lock = field(init=False, factory=threading.Lock)

    def decide(self, state: str, question: Question) -> Decision:
        body = request_body(state, question, model=self.config.model)
        try:
            response = self._http().post("/v1/systemone", json=body)
            if response.is_error:
                raise DecisionFailed(
                    f"HTTP {response.status_code}: {error_message(response)}"
                )
            payload = response.json()
        except httpx.HTTPError as err:
            raise DecisionFailed(f"{type(err).__name__}: {err}") from err
        except ValueError as err:
            raise DecisionFailed(f"the reply is not JSON: {err}") from err
        return evolve(parse(payload, question), decided_by=self.kind)

    def _http(self) -> httpx.Client:
        with self._lock:
            if self._client is None:
                self._client = httpx.Client(
                    base_url=self.config.base_url, timeout=self.config.timeout_s
                )
            return self._client

"""`systemone` decider: a decision model behind vLLM's /v1/systemone endpoint.

The wire format is checked against vLLM 0.35.0 serving `baselabs/elephant-1`
(deploy/serve_decision_model.sh).
"""

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx
from attrs import define, evolve, field
from pydantic import Field, NonNegativeInt, PositiveFloat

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
    retries: NonNegativeInt = Field(
        default=4,
        description="further tries of a call that failed on the network (no "
        "connection, timeout, dropped connection) or got a 5xx reply; a 4xx reply "
        "or a reply off the question is not retried",
    )
    retry_pause_s: PositiveFloat = Field(
        default=4.0,
        description="pause before the first retry, doubled before each next one",
    )
    first_question_alone: bool = Field(
        default=False,
        description="true: the rest go in a second call once it is answered, so "
        "the server can reuse the text it read for the first; pays off only if the "
        "server caches prompt prefixes and puts the text before the questions, "
        "which is unverified for vLLM 0.35's /v1/systemone",
    )


def request_body(state: str, question: Question, *, model: str) -> dict[str, Any]:
    """Return the JSON body that asks `model` one choice question about `state`."""
    return _body(state, {question.name: question}, model=model)


def batch_body(
    state: str, questions: Sequence[Question], *, model: str
) -> dict[str, Any]:
    """Return the JSON body that asks `model` all `questions` about `state` at once.

    Questions are keyed by position, `q0`, `q1` and so on, since their names may
    repeat.
    """
    return _body(
        state, dict(zip(batch_keys(questions), questions, strict=True)), model=model
    )


def batch_keys(questions: Sequence[Question]) -> list[str]:
    """Return the key of each question in a batch body."""
    return [f"q{i}" for i in range(len(questions))]


def _body(
    state: str, questions: Mapping[str, Question], *, model: str
) -> dict[str, Any]:
    return {
        "model": model,
        "state": state,
        "questions": {
            key: {
                "type": "choice",
                "instructions": question.instructions,
                "criteria": dict(question.answers),
            }
            for key, question in questions.items()
        },
    }


def parse(payload: Any, question: Question, *, key: str | None = None) -> Decision:
    """Turn a response payload into a decision; the server's confidence is ignored.

    `key` is the question's key in the reply; None: its name. The reply's tokens
    are those of the whole call.

    Raises:
        DecisionFailed: The answer is missing, outside the question's answers, or
            lacks a probability for some answer.
    """
    key = question.name if key is None else key
    answers = payload.get("answers") if isinstance(payload, Mapping) else None
    entry = answers.get(key) if isinstance(answers, Mapping) else None
    if not isinstance(entry, Mapping):
        raise DecisionFailed(f"no answer to {key} in the reply")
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
    """Decider that asks a System 1 decision model over HTTP."""

    _client: httpx.Client | None = field(init=False, default=None)
    _lock: threading.Lock = field(init=False, factory=threading.Lock)
    _sleep: Callable[[float], None] = field(init=False, default=time.sleep)

    def decide(self, state: str, question: Question) -> Decision:
        payload = self._post(request_body(state, question, model=self.config.model))
        return evolve(parse(payload, question), decided_by=self.kind)

    def decide_all(self, state: str, questions: Sequence[Question]) -> list[Decision]:
        """Ask all `questions`; each decision gets a share of its call's tokens.

        One call, or with `first_question_alone` two: the first question, then
        the rest once it is answered; a failure of either fails them all.
        """
        if self.config.first_question_alone and len(questions) > 1:
            return self._decide_batch(state, questions[:1]) + self._decide_batch(
                state, questions[1:]
            )
        return self._decide_batch(state, questions)

    def _decide_batch(
        self, state: str, questions: Sequence[Question]
    ) -> list[Decision]:
        if not questions:
            return []
        payload = self._post(batch_body(state, questions, model=self.config.model))
        decisions = [
            parse(payload, question, key=key)
            for key, question in zip(batch_keys(questions), questions, strict=True)
        ]
        return [
            evolve(
                d,
                input_tokens=_share(d.input_tokens, i, len(decisions)),
                output_tokens=_share(d.output_tokens, i, len(decisions)),
                decided_by=self.kind,
            )
            for i, d in enumerate(decisions)
        ]

    def _post(self, body: Mapping[str, Any]) -> Any:
        """Return the reply's JSON, trying again after a transient failure.

        A call that failed on the network or got a 5xx reply is tried up to
        `retries` more times, with pauses that start at `retry_pause_s` and double.
        """
        for attempt in range(self.config.retries + 1):
            try:
                return self._post_once(body)
            except _TransientError as err:
                if attempt == self.config.retries:
                    raise DecisionFailed(err.reason) from err
                self._sleep(self.config.retry_pause_s * 2**attempt)
        raise AssertionError("the retry loop returns or raises")

    def _post_once(self, body: Mapping[str, Any]) -> Any:
        try:
            response = self._http().post("/v1/systemone", json=body)
        except httpx.TransportError as err:
            raise _TransientError(f"{type(err).__name__}: {err}") from err
        except httpx.HTTPError as err:
            raise DecisionFailed(f"{type(err).__name__}: {err}") from err
        if response.is_server_error:
            raise _TransientError(
                f"HTTP {response.status_code}: {error_message(response)}"
            )
        if response.is_error:
            raise DecisionFailed(
                f"HTTP {response.status_code}: {error_message(response)}"
            )
        try:
            return response.json()
        except ValueError as err:
            raise DecisionFailed(f"the reply is not JSON: {err}") from err

    def _http(self) -> httpx.Client:
        with self._lock:
            if self._client is None:
                self._client = httpx.Client(
                    base_url=self.config.base_url, timeout=self.config.timeout_s
                )
            return self._client


def _share(total: int, position: int, count: int) -> int:
    """Return the part of `total` tokens of the question at `position` of `count`.

    The parts are whole and sum to `total`; the first ones take the remainder.
    """
    return total // count + (position < total % count)


class _TransientError(Exception):
    """A call failed in a way that trying again may mend; `reason` says how."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason

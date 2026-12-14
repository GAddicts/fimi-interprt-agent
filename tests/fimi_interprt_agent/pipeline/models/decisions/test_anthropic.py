"""`anthropic` decider: structured requests without temperature, and replies parsed."""

import json

import pytest
from anthropic.types import Message, RefusalStopDetails, TextBlock, Usage
from hydra import compose, initialize_config_dir

from nuikit import runs
from nuikit.errors import ConfigError

from fimi_interprt_agent import paths
from fimi_interprt_agent.config import CompareReadersConfig
from fimi_interprt_agent.pipeline.models.decisions.base import (
    DeciderFactory,
    DecisionFailed,
    DecisionRefused,
    Question,
)
from fimi_interprt_agent.pipeline.models.decisions.items import anthropic

QUESTION = Question(name="q", instructions="Is it?", answers={"yes": "y", "no": "n"})


def _message(text: str = "", **fields) -> Message:
    defaults = {
        "id": "msg",
        "content": [TextBlock(type="text", text=text)],
        "model": "claude-haiku-5-5",
        "role": "assistant",
        "stop_reason": "end_turn",
        "type": "message",
        "usage": Usage(input_tokens=30, output_tokens=7),
    }
    return Message(**{**defaults, **fields})


def _compose_haiku(*overrides: str) -> CompareReadersConfig:
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(
            config_name="compare_readers",
            overrides=["stored_run_dir=/x", "decider=haiku", *overrides],
        )
    return CompareReadersConfig.from_hydra(cfg)


def _reply(answer: str, probabilities: dict) -> str:
    return json.dumps({"answer": answer, "probabilities": probabilities})


def test_request_asks_schema_with_every_answer_and_no_temperature():
    params = anthropic.request(
        "a <b> text", QUESTION, model="claude-haiku-5-5", effort="low", max_tokens=2048
    )

    schema = params["output_config"]["format"]["schema"]
    assert (
        schema["properties"]["answer"]["enum"],
        schema["properties"]["probabilities"]["required"],
        params["output_config"]["effort"],
        params["max_tokens"],
    ) == (["yes", "no"], ["yes", "no"], "low", 2048)
    assert "<text>\na <b> text\n</text>" in params["messages"][0]["content"]
    assert "temperature" not in params


def test_reply_parses_into_decision_with_probabilities_scaled_to_one():
    message = _message(_reply("yes", {"yes": 3, "no": 1}))

    decision = anthropic.parse(message, QUESTION)

    assert decision.probabilities == {"yes": 0.75, "no": 0.25}
    assert (decision.answer, decision.confidence) == ("yes", 0.5)
    assert (decision.input_tokens, decision.output_tokens) == (30, 7)


def test_refusal_raises_with_its_category():
    message = _message(
        stop_reason="refusal",
        stop_details=RefusalStopDetails(type="refusal", category="cyber"),
    )

    with pytest.raises(DecisionRefused) as caught:
        anthropic.parse(message, QUESTION)

    assert caught.value.category == "cyber"


def test_reply_cut_at_max_tokens_fails():
    message = _message(_reply("yes", {"yes": 1}), stop_reason="max_tokens")

    with pytest.raises(DecisionFailed, match="max_tokens"):
        anthropic.parse(message, QUESTION)


def test_reply_with_all_zero_probabilities_fails():
    message = _message(_reply("yes", {"yes": 0, "no": 0}))

    with pytest.raises(DecisionFailed, match="zero"):
        anthropic.parse(message, QUESTION)


def test_reply_missing_a_probability_fails():
    message = _message(_reply("yes", {"yes": 1}))

    with pytest.raises(DecisionFailed, match="does not fit"):
        anthropic.parse(message, QUESTION)


def test_decider_without_key_raises_config_error_before_any_call():
    decider = DeciderFactory.from_config({"kind": "anthropic"})

    with pytest.raises(ConfigError, match=r"LLM_API_KEY.*decider=haiku"):
        decider.decide("text", QUESTION)


def test_haiku_preset_validates_with_the_key_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test-not-a-real-key")

    decider = _compose_haiku().decider

    assert isinstance(decider, anthropic.AnthropicDeciderConfig)
    assert decider.api_key is not None
    assert decider.api_key.get_secret_value() == "sk-test-not-a-real-key"


def test_haiku_preset_validates_without_the_variable(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    decider = _compose_haiku().decider

    assert isinstance(decider, anthropic.AnthropicDeciderConfig)
    assert (decider.kind, decider.api_key) == ("anthropic", None)


def test_run_directory_never_holds_the_key(tmp_path):
    key = "sk-test-not-a-real-key"
    cfg = _compose_haiku(f"decider.api_key={key}")

    run_dir = runs.start_run(cfg, name="r", runs_dir=tmp_path / "runs")

    written = [path for path in run_dir.rglob("*") if path.is_file()]
    assert written
    assert all(key not in path.read_text("utf-8") for path in written)
    assert "**********" in (run_dir / "config.yaml").read_text("utf-8")

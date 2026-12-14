"""`anthropic` writer: structured requests without temperature, and replies parsed."""

import json

import pytest
from anthropic.types import Message, RefusalStopDetails, TextBlock, Usage
from hydra import compose, initialize_config_dir

from nuikit import runs
from nuikit.errors import ConfigError

from fimi_interprt_agent import paths
from fimi_interprt_agent.config import NameClustersConfig
from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    WriteRefused,
    WriteRequest,
    WriterFactory,
)
from fimi_interprt_agent.pipeline.models.writers.items import anthropic

SCHEMA = {
    "type": "object",
    "properties": {"narrative": {"type": "string"}},
    "required": ["narrative"],
    "additionalProperties": False,
}
REQUEST = WriteRequest(system="the system", user="the user turn", schema=SCHEMA)


def _message(text: str = "", **fields) -> Message:
    defaults = {
        "id": "msg",
        "content": [TextBlock(type="text", text=text)],
        "model": "claude-haiku-5-5",
        "role": "assistant",
        "stop_reason": "end_turn",
        "type": "message",
        "usage": Usage(input_tokens=40, output_tokens=9),
    }
    return Message(**{**defaults, **fields})


def test_request_sends_system_user_and_schema_without_temperature():
    params = anthropic.request_params(
        REQUEST, model="claude-haiku-5-5", effort="low", max_tokens=4096
    )

    assert params["system"] == "the system"
    assert params["messages"] == [{"role": "user", "content": "the user turn"}]
    assert params["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": SCHEMA},
    }
    assert (params["model"], params["max_tokens"]) == ("claude-haiku-5-5", 4096)
    assert "temperature" not in params


def test_reply_parses_into_its_data_and_tokens():
    written = anthropic.parse(_message(json.dumps({"narrative": "A claim."})))

    assert written.data == {"narrative": "A claim."}
    assert (written.input_tokens, written.output_tokens) == (40, 9)


def test_refusal_raises_with_its_category():
    message = _message(
        stop_reason="refusal",
        stop_details=RefusalStopDetails(type="refusal", category="cyber"),
    )

    with pytest.raises(WriteRefused) as caught:
        anthropic.parse(message)

    assert caught.value.category == "cyber"


def test_reply_cut_at_max_tokens_fails():
    with pytest.raises(WriteFailed, match="max_tokens"):
        anthropic.parse(_message('{"narr', stop_reason="max_tokens"))


def test_reply_that_is_not_a_json_object_fails():
    with pytest.raises(WriteFailed, match="not a JSON object"):
        anthropic.parse(_message('["a"]'))


def test_writer_without_key_raises_config_error_before_any_call():
    writer = WriterFactory.from_config({"kind": "anthropic"})

    with pytest.raises(ConfigError, match=r"LLM_API_KEY.*writer=haiku"):
        writer.write(REQUEST)


def test_run_directory_never_holds_the_key(tmp_path):
    key = "sk-test-not-a-real-key"
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        dict_cfg = compose(
            config_name="name_clusters",
            overrides=["manifest=/x", "writer=haiku", f"writer.api_key={key}"],
        )
    cfg = NameClustersConfig.from_hydra(dict_cfg)

    run_dir = runs.start_run(cfg, name="r", runs_dir=tmp_path / "runs")

    written = [path for path in run_dir.rglob("*") if path.is_file()]
    assert written
    assert all(key not in path.read_text("utf-8") for path in written)
    assert "**********" in (run_dir / "config.yaml").read_text("utf-8")

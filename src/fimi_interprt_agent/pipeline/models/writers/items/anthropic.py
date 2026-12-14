"""`anthropic` writer: a Claude model writes JSON through structured output."""

import json
import threading
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, override

from attrs import define, field
from pydantic import Field, PositiveInt, SecretStr

from nuikit.errors import ConfigError

from fimi_interprt_agent.pipeline.models.writers.base import (
    WriteFailed,
    Writer,
    WriterConfig,
    WriteRefused,
    WriteRequest,
    WriterFactory,
    Written,
)

if TYPE_CHECKING:
    import anthropic
    from anthropic.types import Message


class AnthropicWriterConfig(WriterConfig):
    """Settings of the `anthropic` writer."""

    model: str = "claude-haiku-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = Field(
        default="low", description="low|medium|high|xhigh|max"
    )
    max_tokens: PositiveInt = Field(
        default=4096, description="thinking tokens count toward it"
    )
    api_key: SecretStr | None = Field(
        default=None,
        description="null: the first request fails; writer=haiku reads LLM_API_KEY",
    )


def request_params(
    write_request: WriteRequest, *, model: str, effort: str, max_tokens: int
) -> dict[str, Any]:
    """Return the keyword arguments of `messages.create` for one request.

    No temperature is sent: the model rejects a fixed one.
    """
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": write_request.system,
        "messages": [{"role": "user", "content": write_request.user}],
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": dict(write_request.schema)},
        },
    }


def parse(message: Message) -> Written:
    """Turn a reply into the data it carries and its tokens.

    Raises:
        WriteRefused: The model declined; the category comes from `stop_details`.
        WriteFailed: The reply hit `max_tokens`, has no text, or is not a JSON
            object.
    """
    # conventions: ARC-9 - `stop_reason` is the Messages API's value, not a variant.
    if message.stop_reason == "refusal":
        details = message.stop_details
        raise WriteRefused((details and details.category) or "unspecified")
    if message.stop_reason == "max_tokens":
        raise WriteFailed("the reply stopped at max_tokens; raise writer.max_tokens")
    text = next((block.text for block in message.content if block.type == "text"), None)
    if text is None:
        raise WriteFailed("the reply has no text block")
    try:
        data = json.loads(text)
    except ValueError as err:
        raise WriteFailed(f"the reply is not JSON: {err}") from err
    if not isinstance(data, Mapping):
        raise WriteFailed("the reply is not a JSON object")
    return Written(
        data=data,
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
    )


@WriterFactory.register("anthropic")  # Outermost: attrs replaces the class below it.
@define
class AnthropicWriter(Writer[AnthropicWriterConfig]):
    """Writer that asks a Claude model, one structured call per request.

    The key is `api_key`, which the `haiku` preset reads from `LLM_API_KEY` in the
    environment, loaded from `.env` by the entry point. The client is built at the
    first request, so building the writer needs no key.
    """

    _client: anthropic.Anthropic | None = field(init=False, default=None)
    _lock: threading.Lock = field(init=False, factory=threading.Lock)

    @override
    def write(self, request: WriteRequest) -> Written:
        import anthropic

        params = request_params(
            request,
            model=self.config.model,
            effort=self.config.effort,
            max_tokens=self.config.max_tokens,
        )
        try:
            message = self._api().messages.create(**params)
        except anthropic.AnthropicError as err:
            raise WriteFailed(f"{type(err).__name__}: {err}") from err
        return parse(message)

    def _api(self) -> anthropic.Anthropic:
        import anthropic

        with self._lock:
            if self._client is None:
                if self.config.api_key is None:
                    raise ConfigError(
                        "the anthropic writer has no api_key; put LLM_API_KEY=... "
                        "in .env and select writer=haiku"
                    )
                self._client = anthropic.Anthropic(
                    api_key=self.config.api_key.get_secret_value()
                )
            return self._client

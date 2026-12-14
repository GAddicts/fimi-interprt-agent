"""Writer family: a request for text that follows a schema, the reply, and the base."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from attrs import define, frozen

from nuikit.registry import Configurable, ConfigurableFactory, KindConfig


@frozen
class WriteRequest:
    """One call: instructions, the user turn, and the JSON schema the reply follows."""

    system: str
    user: str
    schema: Mapping[str, Any]


@frozen
class Written:
    """A reply that follows the request's schema, and the tokens it cost."""

    data: Mapping[str, Any]
    input_tokens: int
    output_tokens: int


class WriteRefused(Exception):  # noqa: N818 - the caller records it as an outcome, not an error.
    """Model declined to write; `category` names why, as the model reports it."""

    def __init__(self, category: str) -> None:
        super().__init__(category)
        self.category = category


class WriteFailed(Exception):  # noqa: N818 - the caller records it as an outcome, not an error.
    """No usable reply: a transport error, a cut reply or one off the schema."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class WriterConfig(KindConfig):
    """Settings every `writer` kind shares."""


@define
class Writer[C: WriterConfig](Configurable[C], ABC):
    """Model that writes a reply to a request, following the request's schema."""

    @abstractmethod
    def write(self, request: WriteRequest) -> Written:
        """Answer `request` with data that follows its schema.

        Raises:
            WriteRefused: The model declined to write.
            WriteFailed: No usable reply came back.
        """


class WriterFactory(ConfigurableFactory[Writer[Any]]):
    """Registry of `writer` kinds; `writer=KIND` selects one."""

    config_group = "writer"

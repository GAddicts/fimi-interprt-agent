"""`scripted` writer: fixed replies in turn, free, so no command pays by default."""

import threading
from typing import Any, override

from attrs import define, field
from pydantic import Field

from fimi_interprt_agent.pipeline.models.writers.base import (
    Writer,
    WriterConfig,
    WriteRequest,
    WriterFactory,
    Written,
)


class ScriptedWriterConfig(WriterConfig):
    """Settings of the `scripted` writer."""

    replies: list[dict[str, Any]] = Field(
        default=[{"narratives": ["A scripted writer wrote this sentence."]}],
        min_length=1,
        description="returned in order, from the first again after the last",
    )


@WriterFactory.register("scripted")  # Outermost: attrs replaces the class below it.
@define
class ScriptedWriter(Writer[ScriptedWriterConfig]):
    """Writer that returns its configured replies in turn, with no tokens."""

    _calls: int = field(init=False, default=0)
    _lock: threading.Lock = field(init=False, factory=threading.Lock)

    @override
    def write(self, request: WriteRequest) -> Written:
        with self._lock:
            reply = self.config.replies[self._calls % len(self.config.replies)]
            self._calls += 1
        return Written(data=dict(reply), input_tokens=0, output_tokens=0)

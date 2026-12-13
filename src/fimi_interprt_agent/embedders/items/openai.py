"""`openai` embedder: a model behind an OpenAI-compatible `/v1/embeddings` server.

The wire format follows the OpenAI embeddings API as vLLM serves it and is not yet
checked against a running server.
"""

import threading
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
import numpy as np
from attrs import define, field
from numpy.typing import NDArray
from pydantic import Field, PositiveFloat, PositiveInt

from nuikit.errors import DataError

from fimi_interprt_agent.embedders.base import (
    Embedder,
    EmbedderConfig,
    EmbedderFactory,
)


class OpenAIEmbedderConfig(EmbedderConfig):
    """Settings of the `openai` embedder."""

    base_url: str = "http://localhost:8002"
    model: str = Field(description="name the server serves the model under")
    revision: str = Field(
        pattern=r"^[0-9a-f]{40}$",
        description=(
            "commit sha of the served model; recorded in the manifest, not sent "
            "to the server"
        ),
    )
    batch_size: PositiveInt = 64
    timeout_s: PositiveFloat = 60.0


def request_body(texts: Sequence[str], *, model: str) -> dict[str, Any]:
    """Return the JSON body that asks `model` to embed `texts`."""
    return {"model": model, "input": list(texts)}


def parse(payload: Any, count: int) -> NDArray[np.float32]:
    """Turn a reply into an array of `count` rows, ordered by each item's `index`.

    Raises:
        DataError: The reply has not one vector per text, an index is missing or
            repeated, or the vectors differ in length.
    """
    data = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(data, list) or len(data) != count:
        got = len(data) if isinstance(data, list) else "no"
        raise DataError(
            f"the embedding server returned {got} vectors for {count} texts; "
            "check that `embedder.model` names an embedding model the server serves"
        )
    rows: dict[int, list[float]] = {}
    for item in data:
        index = item.get("index") if isinstance(item, Mapping) else None
        vector = item.get("embedding") if isinstance(item, Mapping) else None
        if not isinstance(index, int) or not isinstance(vector, list):
            raise DataError(
                "the embedding server returned an item without an index and an "
                "embedding; check that `embedder.base_url` points at /v1/embeddings"
            )
        if index in rows or not 0 <= index < count:
            raise DataError(
                f"the embedding server returned index {index} twice or outside "
                f"0..{count - 1}; check that `embedder.base_url` points at one server"
            )
        rows[index] = vector
    if len({len(vector) for vector in rows.values()}) > 1:
        raise DataError(
            "the embedding server returned vectors of different lengths; "
            "check that `embedder.base_url` points at one server"
        )
    return np.asarray([rows[i] for i in range(count)], dtype=np.float32)


def _message(response: httpx.Response) -> str:
    """Return the server's error message, or the empty string when the body has none."""
    try:
        body = response.json()
    except ValueError:
        return ""
    error = body.get("error") if isinstance(body, Mapping) else None
    if isinstance(error, Mapping):
        error = error.get("message")
    if error is None and isinstance(body, Mapping):
        error = body.get("message")
    return error if isinstance(error, str) else ""


@EmbedderFactory.register("openai")  # Outermost: attrs replaces the class below it.
@define
class OpenAIEmbedder(Embedder[OpenAIEmbedderConfig]):
    """Embedder that posts texts in batches to an OpenAI-compatible server.

    The HTTP client is made at the first `embed` call.
    """

    _client: httpx.Client | None = field(init=False, default=None)
    _lock: threading.Lock = field(init=False, factory=threading.Lock)

    @property
    def model(self) -> str:
        return self.config.model

    @property
    def revision(self) -> str:
        return self.config.revision

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        size = self.config.batch_size
        batches = [
            self._embed_batch(texts[start : start + size])
            for start in range(0, len(texts), size)
        ]
        return np.concatenate(batches)

    def _embed_batch(self, texts: Sequence[str]) -> NDArray[np.float32]:
        body = request_body(texts, model=self.config.model)
        remedy = (
            f"check that `embedder.base_url` ({self.config.base_url}) "
            "is a running server"
        )
        try:
            response = self._http().post("/v1/embeddings", json=body)
        except httpx.HTTPError as err:
            raise DataError(
                f"the embedding request failed: {type(err).__name__}: {err}; {remedy}"
            ) from err
        if not response.is_success:
            message = _message(response)
            detail = f": {message}" if message else ""
            raise DataError(
                f"the embedding server answered {response.status_code}{detail}; "
                f"{remedy}"
            )
        try:
            payload = response.json()
        except ValueError as err:
            raise DataError(
                f"the embedding server's reply is not JSON: {err}; {remedy}"
            ) from err
        return parse(payload, len(texts))

    def _http(self) -> httpx.Client:
        with self._lock:
            if self._client is None:
                self._client = httpx.Client(
                    base_url=self.config.base_url, timeout=self.config.timeout_s
                )
            return self._client

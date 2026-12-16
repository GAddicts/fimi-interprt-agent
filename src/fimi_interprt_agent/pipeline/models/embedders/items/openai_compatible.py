"""`openai_compatible` embedder: a model behind an OpenAI-style /v1/embeddings route.

vLLM serving an embedding model and text-embeddings-inference both offer the route;
the body and reply follow the OpenAI embeddings format.
"""

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, override

import httpx
import numpy as np
from attrs import define, field
from numpy.typing import NDArray
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt

from fimi_interprt_agent.pipeline.models.embedders.base import (
    Embedder,
    EmbedderConfig,
    EmbedderFactory,
    EmbedFailed,
    normalise_rows,
)


class OpenaiCompatibleEmbedderConfig(EmbedderConfig):
    """Settings of the `openai_compatible` embedder."""

    base_url: str = "http://localhost:8001"
    model: str = Field(
        description="must be the model of the vectors compared with these: the "
        "manifest's chunk embeddings, or the store's hf_name"
    )
    revision: str = Field(
        description="the revision the server serves; checked against the "
        "manifest's chunk embeddings, not the store's, which record none"
    )
    batch_size: PositiveInt = 64
    timeout_s: PositiveFloat = 60.0
    retries: NonNegativeInt = Field(
        default=4,
        description="further tries of a call that failed on the network or got a "
        "5xx reply",
    )
    retry_pause_s: PositiveFloat = Field(
        default=4.0,
        description="pause before the first retry, doubled before each next one",
    )


def request_body(texts: Sequence[str], *, model: str) -> dict[str, Any]:
    """Return the JSON body that asks `model` for the vectors of `texts`."""
    return {"model": model, "input": list(texts), "encoding_format": "float"}


def parse(payload: Any, count: int) -> NDArray[np.float32]:
    """Return the reply's vectors in the order of the request, unit length.

    Raises:
        EmbedFailed: The reply lacks `data`, an entry or its vector, or the
            vectors differ in length.
    """
    data = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(data, list) or len(data) != count:
        raise EmbedFailed(f"the reply holds no list of {count} vectors under `data`")
    by_index: dict[int, list[float]] = {}
    for position, entry in enumerate(data):
        if not isinstance(entry, Mapping) or not isinstance(
            entry.get("embedding"), list
        ):
            raise EmbedFailed(f"entry {position} of the reply has no `embedding`")
        by_index[int(entry.get("index", position))] = entry["embedding"]
    if sorted(by_index) != list(range(count)):
        raise EmbedFailed("the reply's indices do not cover the request")
    vectors = [by_index[i] for i in range(count)]
    if len({len(v) for v in vectors}) > 1:
        raise EmbedFailed("the reply's vectors differ in length")
    return normalise_rows(np.array(vectors, dtype=np.float64).reshape(count, -1))


@EmbedderFactory.register("openai_compatible")  # Outermost: attrs replaces the class.
@define
class OpenaiCompatibleEmbedder(Embedder[OpenaiCompatibleEmbedderConfig]):
    """Embedder that asks a served embedding model over HTTP, a batch per call."""

    _client: httpx.Client | None = field(init=False, default=None)
    _lock: threading.Lock = field(init=False, factory=threading.Lock)
    _sleep: Callable[[float], None] = field(init=False, default=time.sleep)

    @property
    @override
    def model(self) -> str:
        return self.config.model

    @property
    @override
    def revision(self) -> str:
        return self.config.revision

    @override
    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        size = self.config.batch_size
        parts = [
            parse(
                self._post(request_body(texts[i : i + size], model=self.config.model)),
                len(texts[i : i + size]),
            )
            for i in range(0, len(texts), size)
        ]
        if not parts:
            return np.empty((0, 0), dtype=np.float32)
        if len({p.shape[1] for p in parts}) > 1:
            raise EmbedFailed("the replies' vectors differ in length")
        return np.concatenate(parts)

    def _post(self, body: Mapping[str, Any]) -> Any:
        """Return the reply's JSON, trying again after a transient failure."""
        for attempt in range(self.config.retries + 1):
            try:
                return self._post_once(body)
            except _TransientError as err:
                if attempt == self.config.retries:
                    raise EmbedFailed(err.reason) from err
                self._sleep(self.config.retry_pause_s * 2**attempt)
        raise AssertionError("the retry loop returns or raises")

    def _post_once(self, body: Mapping[str, Any]) -> Any:
        try:
            response = self._http().post("/v1/embeddings", json=body)
        except httpx.TransportError as err:
            raise _TransientError(f"{type(err).__name__}: {err}") from err
        except httpx.HTTPError as err:
            raise EmbedFailed(f"{type(err).__name__}: {err}") from err
        if response.is_server_error:
            raise _TransientError(f"HTTP {response.status_code}: {response.text[:200]}")
        if response.is_error:
            raise EmbedFailed(f"HTTP {response.status_code}: {response.text[:200]}")
        try:
            return response.json()
        except ValueError as err:
            raise EmbedFailed(f"the reply is not JSON: {err}") from err

    def _http(self) -> httpx.Client:
        with self._lock:
            if self._client is None:
                self._client = httpx.Client(
                    base_url=self.config.base_url, timeout=self.config.timeout_s
                )
            return self._client


class _TransientError(Exception):
    """A call failed in a way that trying again may mend; `reason` says how."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason

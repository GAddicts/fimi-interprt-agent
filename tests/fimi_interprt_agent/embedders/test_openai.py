"""`openai` embedder: request bodies, reply parsing and batching over a fake server."""

import json

import httpx
import numpy as np
import pytest
from pydantic import ValidationError

from nuikit.errors import DataError

from fimi_interprt_agent.embedders.base import EmbedderFactory
from fimi_interprt_agent.embedders.items import openai

SHA = "8a7f00aac812071b69403df470f1038ec85f8925"


def _reply(vectors: list[list[float]], order: list[int] | None = None) -> dict:
    order = order if order is not None else list(range(len(vectors)))
    return {
        "data": [{"index": i, "embedding": vectors[i]} for i in order],
        "model": "m",
        "usage": {},
    }


def _embedder(handler, batch_size: int = 64) -> openai.OpenAIEmbedder:
    embedder = openai.OpenAIEmbedder(
        openai.OpenAIEmbedderConfig(
            kind="openai", model="m", revision=SHA, batch_size=batch_size
        )
    )
    # The embedder makes its client on first use; a test hands it one over a fake.
    embedder._client = httpx.Client(
        base_url="http://fake", transport=httpx.MockTransport(handler)
    )
    return embedder


def test_request_body_names_model_and_lists_texts():
    assert openai.request_body(["a", "b"], model="m") == {
        "model": "m",
        "input": ["a", "b"],
    }


def test_reply_with_items_out_of_order_comes_back_in_index_order():
    payload = _reply([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], order=[2, 0, 1])

    vectors = openai.parse(payload, 3)

    assert vectors.tolist() == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]


def test_reply_with_fewer_vectors_than_texts_is_refused():
    with pytest.raises(DataError, match="1 vectors for 2 texts"):
        openai.parse(_reply([[1.0]]), 2)


def test_reply_with_repeated_index_is_refused():
    payload = {
        "data": [
            {"index": 0, "embedding": [1.0]},
            {"index": 0, "embedding": [2.0]},
        ]
    }

    with pytest.raises(DataError, match="index 0 twice"):
        openai.parse(payload, 2)


def test_reply_with_missing_index_is_refused():
    payload = {
        "data": [
            {"index": 0, "embedding": [1.0]},
            {"index": 5, "embedding": [2.0]},
        ]
    }

    with pytest.raises(DataError, match="index 5"):
        openai.parse(payload, 2)


def test_reply_with_vectors_of_different_lengths_is_refused():
    with pytest.raises(DataError, match="different lengths"):
        openai.parse(_reply([[1.0], [1.0, 2.0]]), 2)


def test_five_texts_with_batch_size_two_make_three_requests_in_input_order():
    batches = []

    def handler(request):
        texts = json.loads(request.content)["input"]
        batches.append(texts)
        return httpx.Response(200, json=_reply([[float(t)] for t in texts]))

    vectors = _embedder(handler, batch_size=2).embed(["0", "1", "2", "3", "4"])

    assert batches == [["0", "1"], ["2", "3"], ["4"]]
    assert vectors.shape == (5, 1)
    assert vectors.dtype == np.float32
    assert vectors[:, 0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_empty_input_returns_empty_array_without_calling_the_server():
    def handler(request):
        raise AssertionError("the server must not be called")

    assert _embedder(handler).embed([]).shape == (0, 0)


def test_error_status_carries_the_servers_message():
    def handler(request):
        return httpx.Response(400, json={"error": {"message": "model not found"}})

    with pytest.raises(DataError, match=r"400.*model not found.*embedder\.base_url"):
        _embedder(handler).embed(["a"])


def test_transport_error_names_base_url_as_remedy():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(DataError, match=r"ConnectError.*embedder\.base_url"):
        _embedder(handler).embed(["a"])


def test_revision_that_is_not_a_commit_sha_is_refused():
    with pytest.raises(ValidationError):
        EmbedderFactory.from_config(
            {"kind": "openai", "model": "m", "revision": "main"}
        )


def test_embedder_builds_without_opening_a_connection():
    embedder = EmbedderFactory.from_config(
        {"kind": "openai", "model": "m", "revision": SHA}
    )

    assert (embedder.model, embedder.revision) == ("m", SHA)

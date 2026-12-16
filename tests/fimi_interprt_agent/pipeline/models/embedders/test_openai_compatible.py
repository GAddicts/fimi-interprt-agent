"""`openai_compatible` embedder: request bodies, reply parsing, batches and retries."""

import json

import httpx
import numpy as np
import pytest

from fimi_interprt_agent.pipeline.models.embedders.base import (
    EmbedderFactory,
    EmbedFailed,
)
from fimi_interprt_agent.pipeline.models.embedders.items import openai_compatible


def test_the_body_names_the_model_and_every_text():
    assert openai_compatible.request_body(["a", "b"], model="m") == {
        "model": "m",
        "input": ["a", "b"],
        "encoding_format": "float",
    }


def test_a_reply_is_put_back_in_request_order_and_made_unit_length():
    payload = {
        "data": [
            {"index": 1, "embedding": [0.0, 2.0]},
            {"index": 0, "embedding": [3.0, 4.0]},
        ]
    }

    vectors = openai_compatible.parse(payload, 2)

    assert np.allclose(vectors, [[0.6, 0.8], [0.0, 1.0]])


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ({}, "no list of 2"),
        ({"data": [{"embedding": [1.0]}]}, "no list of 2"),
        ({"data": [{"embedding": [1.0]}, {"index": 1}]}, "no `embedding`"),
        ({"data": [{"embedding": [1.0]}, {"embedding": [1.0, 2.0]}]}, "differ"),
        ({"data": [{"embedding": [0.0]}, {"embedding": [1.0]}]}, "zero"),
    ],
)
def test_a_reply_off_the_format_fails(payload, reason):
    with pytest.raises(EmbedFailed, match=reason):
        openai_compatible.parse(payload, 2)


def _embedder(handler, **config):
    embedder = openai_compatible.OpenaiCompatibleEmbedder(
        openai_compatible.OpenaiCompatibleEmbedderConfig(
            kind="openai_compatible", model="m", revision="r", **config
        )
    )
    embedder._client = httpx.Client(
        base_url="http://fake", transport=httpx.MockTransport(handler)
    )
    embedder._sleep = lambda _: None
    return embedder


def test_texts_go_in_batches_and_come_back_in_order():
    sizes = []

    def handler(request):
        texts = json.loads(request.content)["input"]
        sizes.append(len(texts))
        data = [
            {"index": i, "embedding": [1.0, float(len(t))]} for i, t in enumerate(texts)
        ]
        return httpx.Response(200, json={"data": data})

    vectors = _embedder(handler, batch_size=2).embed(["a", "bb", "ccc"])

    assert sizes == [2, 1]
    assert vectors.shape == (3, 2)
    assert vectors[2][1] > vectors[1][1] > vectors[0][1]


def test_a_server_error_is_retried_and_a_client_error_is_not():
    calls = []

    def flaky(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.0]}]})

    assert _embedder(flaky).embed(["a"]).shape == (1, 2)
    assert len(calls) == 2

    def refusing(request):
        return httpx.Response(400, text="bad model")

    with pytest.raises(EmbedFailed, match="HTTP 400: bad model"):
        _embedder(refusing).embed(["a"])


def test_the_model_and_revision_it_names_are_the_configured_ones():
    embedder = EmbedderFactory.from_config(
        {"kind": "openai_compatible", "model": "m", "revision": "r"}
    )

    assert (embedder.model, embedder.revision) == ("m", "r")

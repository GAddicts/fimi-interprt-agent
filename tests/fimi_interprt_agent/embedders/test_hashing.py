"""`hashing` embedder: the same text gets the same vector in every process."""

import numpy as np

from fimi_interprt_agent.embedders.base import EmbedderFactory


def test_equal_texts_get_equal_vectors_from_separately_built_embedders():
    first = EmbedderFactory.from_config({"kind": "hashing"})
    second = EmbedderFactory.from_config({"kind": "hashing"})

    a = first.embed(["the weather is fine today", "other"])
    b = second.embed(["the weather is fine today"])

    assert (a.shape, a.dtype) == ((2, 256), np.float32)
    np.testing.assert_array_equal(a[0], b[0])


def test_different_texts_get_different_vectors():
    embedder = EmbedderFactory.from_config({"kind": "hashing", "dimensions": 64})

    vectors = embedder.embed(["the army advances", "prices of bread rise"])

    assert not np.array_equal(vectors[0], vectors[1])

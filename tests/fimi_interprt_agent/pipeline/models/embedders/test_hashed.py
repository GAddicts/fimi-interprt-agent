"""`hashed` embedder: equal texts get equal unit vectors, free and offline."""

import numpy as np

from fimi_interprt_agent.pipeline.models.embedders.base import EmbedderFactory


def test_equal_texts_get_equal_unit_vectors_of_the_set_dimension():
    embedder = EmbedderFactory.from_config({"kind": "hashed", "dim": 5})

    vectors = embedder.embed(["a sentence", "another", "a sentence"])

    assert vectors.shape == (3, 5)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.array_equal(vectors[0], vectors[2])
    assert not np.allclose(vectors[0], vectors[1])
    assert (embedder.model, embedder.revision) == (None, None)


def test_no_text_gives_an_empty_array():
    embedder = EmbedderFactory.from_config({"kind": "hashed"})

    assert embedder.embed([]).shape == (0, 8)

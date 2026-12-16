"""`hashed` embedder: vectors drawn from a hash of each text, free and offline."""

import hashlib
from collections.abc import Sequence
from typing import override

import numpy as np
from attrs import define
from numpy.typing import NDArray
from pydantic import Field, PositiveInt

from fimi_interprt_agent.pipeline.models.embedders.base import (
    Embedder,
    EmbedderConfig,
    EmbedderFactory,
    normalise_rows,
)


class HashedEmbedderConfig(EmbedderConfig):
    """Settings of the `hashed` embedder."""

    dim: PositiveInt = Field(
        default=8, description="must equal the dimension of the chunk embeddings"
    )


@EmbedderFactory.register("hashed")  # Outermost: attrs replaces the class below it.
@define
class HashedEmbedder(Embedder[HashedEmbedderConfig]):
    """Embedder whose vector of a text is random but fixed by the text alone.

    Equal texts get equal vectors and others are nearly orthogonal, so it tells
    only whether two sentences are the same: for tests and dry runs.
    """

    @override
    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        rows = [
            np.random.default_rng(
                int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:8], "big")
            ).normal(size=self.config.dim)
            for t in texts
        ]
        return normalise_rows(np.array(rows).reshape(len(texts), self.config.dim))

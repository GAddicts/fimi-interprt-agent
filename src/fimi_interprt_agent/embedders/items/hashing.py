"""`hashing` embedder: character n-grams hashed into buckets, free and deterministic."""

import hashlib
from collections.abc import Sequence

import numpy as np
from attrs import define
from numpy.typing import NDArray
from pydantic import Field, PositiveInt

from fimi_interprt_agent.embedders.base import (
    Embedder,
    EmbedderConfig,
    EmbedderFactory,
)


class HashingEmbedderConfig(EmbedderConfig):
    """Settings of the `hashing` embedder."""

    dimensions: PositiveInt = 256
    ngram_size: PositiveInt = Field(default=3, description="characters per n-gram")


@EmbedderFactory.register("hashing")  # Outermost: attrs replaces the class below it.
@define
class HashingEmbedder(Embedder[HashingEmbedderConfig]):
    """Embedder that counts the case-folded character n-grams of a text per bucket.

    Buckets come from blake2b, never Python's salted `hash`, so a text gets the same
    vector in every process. A text shorter than `ngram_size` gets a zero vector.
    """

    @property
    def model(self) -> str:
        return "char-ngram-hashing"

    @property
    def revision(self) -> str:
        return f"blake2b-n{self.config.ngram_size}-d{self.config.dimensions}"

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        size, dimensions = self.config.ngram_size, self.config.dimensions
        vectors = np.zeros((len(texts), dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            folded = text.casefold()
            for start in range(len(folded) - size + 1):
                gram = folded[start : start + size].encode("utf-8")
                digest = hashlib.blake2b(gram, digest_size=8).digest()
                vectors[row, int.from_bytes(digest, "big") % dimensions] += 1.0
        return vectors

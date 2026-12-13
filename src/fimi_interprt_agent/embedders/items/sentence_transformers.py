"""`sentence_transformers` embedder: a Hugging Face model at a pinned revision."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from attrs import define, field
from numpy.typing import NDArray
from pydantic import Field, PositiveInt

from fimi_interprt_agent.embedders.base import (
    Embedder,
    EmbedderConfig,
    EmbedderFactory,
)


class SentenceTransformersEmbedderConfig(EmbedderConfig):
    """Settings of the `sentence_transformers` embedder."""

    model: str = "jinaai/jina-embeddings-v5-text-nano"
    # The main branch of jinaai/jina-embeddings-v5-text-nano on 2026-12-13, from
    # huggingface_hub's `model_info`.
    revision: str = Field(
        default="8a7f00aac812071b69403df470f1038ec85f8925",
        pattern=r"^[0-9a-f]{40}$",
        description="commit sha of the model repository; never a branch or tag",
    )
    task: str | None = Field(
        default="clustering",
        description=(
            "clustering|text-matching|retrieval|classification, the adapter a "
            "jina-embeddings-v5 model uses; null: send none, for other models"
        ),
    )
    batch_size: PositiveInt = 32
    truncate_dim: PositiveInt | None = Field(
        default=None, description="keep the first n dimensions; null: all"
    )
    max_length_tokens: PositiveInt | None = Field(
        default=None, description="tokens kept per text; null: the model's limit"
    )
    device: str | None = Field(
        default=None, description="cpu|mps|cuda; null: the library picks"
    )
    trust_remote_code: bool = Field(
        default=True,
        description=(
            "run code from the model's repository when loading it; that code is "
            "why `revision` must be a commit sha"
        ),
    )


@EmbedderFactory.register("sentence_transformers")  # Outermost: attrs replaces it.
@define
class SentenceTransformersEmbedder(Embedder[SentenceTransformersEmbedderConfig]):
    """Embedder backed by a `SentenceTransformer`, loaded at the first `embed` call.

    Needs the `embeddings` extra: `uv sync --extra embeddings`.
    """

    _model: Any = field(init=False, default=None)

    @property
    def model(self) -> str:
        return self.config.model

    @property
    def revision(self) -> str:
        return self.config.revision

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        extra = {} if self.config.task is None else {"task": self.config.task}
        vectors = self._loaded().encode(
            list(texts),
            batch_size=self.config.batch_size,
            truncate_dim=self.config.truncate_dim,
            convert_to_numpy=True,
            show_progress_bar=False,
            **extra,
        )
        return np.asarray(vectors, dtype=np.float32)

    def _loaded(self) -> Any:
        if self._model is None:
            from sentence_transformers import (  # pyright: ignore[reportMissingImports]
                SentenceTransformer,
            )

            self._model = SentenceTransformer(
                self.config.model,
                revision=self.config.revision,
                trust_remote_code=self.config.trust_remote_code,
                device=self.config.device,
            )
            if self.config.max_length_tokens is not None:
                self._model.max_seq_length = self.config.max_length_tokens
        return self._model

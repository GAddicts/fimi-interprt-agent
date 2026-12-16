"""Embedder family: sentences in, unit-length vectors out, and the base."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
from attrs import define
from numpy.typing import NDArray

from nuikit.registry import Configurable, ConfigurableFactory, KindConfig


class EmbedFailed(Exception):  # noqa: N818 - the caller turns it into a user error.
    """No usable vectors: a transport error, a bad status or a reply off the format."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class EmbedderConfig(KindConfig):
    """Settings every `embedder` kind shares."""


@define
class Embedder[C: EmbedderConfig](Configurable[C], ABC):
    """Model that embeds sentences in the space of the clustering tool's vectors."""

    @property
    def model(self) -> str | None:
        """Return the model the vectors come from; None for a kind with no model."""
        return None

    @property
    def revision(self) -> str | None:
        """Return the model's revision; None for a kind with no model."""
        return None

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Return one unit-length vector per text, in order, as an n by d array.

        Raises:
            EmbedFailed: No usable vectors came back.
        """


def normalise_rows(vectors: NDArray[np.floating]) -> NDArray[np.float32]:
    """Return `vectors` as float32 rows of unit length.

    Raises:
        EmbedFailed: A row is zero.
    """
    rows = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1)
    if not np.all(norms > 0):
        raise EmbedFailed(f"{int(np.sum(~(norms > 0)))} vectors are zero")
    return rows / norms[:, None]


class EmbedderFactory(ConfigurableFactory[Embedder[Any]]):
    """Registry of `embedder` kinds; `embedder=KIND` selects one."""

    config_group = "embedder"

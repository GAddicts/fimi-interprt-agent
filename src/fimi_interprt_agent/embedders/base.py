"""Embedder family: models that turn texts into vectors, and the base."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
from attrs import define
from numpy.typing import NDArray

from nuikit.registry import Configurable, ConfigurableFactory, KindConfig


class EmbedderConfig(KindConfig):
    """Settings every `embedder` kind shares."""


@define
class Embedder[C: EmbedderConfig](Configurable[C], ABC):
    """Model that embeds texts, named by the model and revision a manifest records."""

    @property
    @abstractmethod
    def model(self) -> str: ...

    @property
    @abstractmethod
    def revision(self) -> str: ...

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Return one row per text, n by d."""


class EmbedderFactory(ConfigurableFactory[Embedder[Any]]):
    """Registry of `embedder` kinds; `embedder=KIND` selects one."""

    config_group = "embedder"

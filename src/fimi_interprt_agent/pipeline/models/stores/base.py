"""Store family: the database of messages, their links and vectors, and the base."""

import re
from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence
from datetime import datetime
from typing import Any

import numpy as np
from attrs import define, frozen
from numpy.typing import NDArray

from nuikit.registry import Configurable, ConfigurableFactory, KindConfig

# What `link_key` strips, in order; a kind that matches keys in its query language
# uses these patterns, so its keys and `link_key`'s agree.
SCHEME_PATTERN = r"^[a-z][a-z0-9+.-]*://"
HOST_PREFIX_PATTERN = r"^(www\.|m\.|amp\.)"
QUERY_PATTERN = r"[?#].*$"
TRAILING_SLASH_PATTERN = r"/+$"


class StoreFailed(Exception):  # noqa: N818 - the caller turns it into a user error.
    """A query failed or the store could not be reached; `reason` says how."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@frozen
class VectorModel:
    """The model a store's vectors come from: its id, its name and their dimension."""

    model_id: str
    name: str
    dims: int


@frozen
class NearPost:
    """A message among the nearest to a vector; one row per chunk that came back."""

    message_id: str
    similarity: float
    platform: str
    posted_at: datetime | None


@frozen
class LinkingPost:
    """A message that carries `url`, whose `link_key` was asked for."""

    message_id: str
    url: str
    platform: str
    posted_at: datetime | None


def link_key(url: str) -> str:
    """Return the coarse key a store matches links by.

    Lowercase, without scheme, a leading `www.`, `m.` or `amp.`, query, fragment
    or trailing slashes: two links to one page share it, and so may links that
    differ only in their query.
    """
    key = url.lower()
    for pattern in (
        SCHEME_PATTERN,
        HOST_PREFIX_PATTERN,
        QUERY_PATTERN,
        TRAILING_SLASH_PATTERN,
    ):
        key = re.sub(pattern, "", key, count=1)
    return key


class StoreConfig(KindConfig):
    """Settings every `store` kind shares."""


@define
class Store[C: StoreConfig](Configurable[C], ABC):
    """Database of messages, the links they carry and their sentence vectors.

    A kind connects on first use and holds its connection until `close`.
    """

    @abstractmethod
    def check(self) -> VectorModel:
        """Connect and return the model of the vectors searched.

        Raises:
            ConfigError: The store cannot be reached as configured, or holds no
                usable vectors of the configured model.
        """

    @abstractmethod
    def nearest(
        self,
        vector: NDArray[np.float32],
        *,
        k: int,
        platforms_exclude: Collection[str],
    ) -> list[NearPost]:
        """Return the `k` vectors nearest to `vector`, nearest first.

        Messages of a platform in `platforms_exclude` are left out.

        Raises:
            StoreFailed: The query failed.
        """

    @abstractmethod
    def permalinks(self, message_ids: Sequence[str]) -> dict[str, str]:
        """Return the permalink of each of `message_ids` that has one, by those ids.

        `message_ids` are a run's article ids, which a kind maps to its own.

        Raises:
            StoreFailed: The query failed.
        """

    @abstractmethod
    def linking(
        self, keys: Collection[str], *, platforms_exclude: Collection[str]
    ) -> list[LinkingPost]:
        """Return every link whose `link_key` is in `keys`, with its message.

        Messages of a platform in `platforms_exclude` are left out.

        Raises:
            StoreFailed: The query failed.
        """

    @abstractmethod
    def texts(self, message_ids: Sequence[str]) -> dict[str, str]:
        """Return the text of each of `message_ids` the store holds.

        Raises:
            StoreFailed: The query failed.
        """

    def close(self) -> None:
        """Close the connection, if one is open."""


class StoreFactory(ConfigurableFactory[Store[Any]]):
    """Registry of `store` kinds; `store=KIND` selects one."""

    config_group = "store"

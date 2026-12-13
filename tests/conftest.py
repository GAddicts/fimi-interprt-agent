"""Fixtures shared by the tests of several modules."""

from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture
def write_table() -> Callable[[Path, str, dict[str, list]], None]:
    """Return a function that writes `columns` as `<name>.parquet` in `folder`."""

    def write(folder: Path, name: str, columns: dict[str, list]) -> None:
        pq.write_table(pa.table(columns), folder / f"{name}.parquet")

    return write

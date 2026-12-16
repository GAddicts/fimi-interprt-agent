"""Repository paths, resolved from the `.project-root` marker, and the environment."""

import os
from pathlib import Path

import rootutils  # pyright: ignore[reportMissingTypeStubs]

ROOT: Path = rootutils.find_root(search_from=__file__, indicator=".project-root")

CONFIGS_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
PROMPTS_DIR = ROOT / "prompts"
RUNS_DIR = ROOT / "runs"


def environment_value(name: str) -> str | None:
    """Return the environment variable `name`; None when it is unset or empty.

    Entry points load `.env` into the environment first (ENV-2).
    """
    return os.environ.get(name) or None

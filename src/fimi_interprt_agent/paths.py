"""Repository paths, resolved from the `.project-root` marker."""

from pathlib import Path

import rootutils  # pyright: ignore[reportMissingTypeStubs]

ROOT: Path = rootutils.find_root(search_from=__file__, indicator=".project-root")

CONFIGS_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
PROMPTS_DIR = ROOT / "prompts"
RUNS_DIR = ROOT / "runs"

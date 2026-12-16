"""Repository-wide invariants: configs compose and are fresh, import layers hold."""

from typing import Any, cast

import pytest
from hydra import compose, initialize_config_dir
from importlinter.cli import lint_imports
from omegaconf import OmegaConf

from nuikit import configgen, registry

from fimi_interprt_agent import paths
from fimi_interprt_agent.config import GENERATED

MIRRORS = [f for f in GENERATED if f.path.startswith("defaults/")]
# Values an entry config leaves for every run to name on the command line.
NAMED_PER_RUN = {"trace_posts": ["run_dir=runs/any"]}


@pytest.mark.parametrize("mirror", MIRRORS, ids=lambda f: f.path)
def test_entry_config_composes_its_mirror_and_validates(mirror):
    entry = mirror.path.removeprefix("defaults/").removesuffix(".yaml")
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(config_name=entry, overrides=NAMED_PER_RUN.get(entry, []))

    mirror.schema.from_hydra(cfg)
    assert set(OmegaConf.load(paths.CONFIGS_DIR / mirror.path)) <= set(cfg)


def test_generated_configs_are_fresh():
    files = [*GENERATED, *registry.config_files("fimi_interprt_agent")]

    assert configgen.stale(files, paths.CONFIGS_DIR) == [], "run `make configs`"


def test_every_kind_without_required_fields_builds_from_its_generated_yaml():
    for factory in registry.families("fimi_interprt_agent"):
        for kind in factory.list_registered():
            yaml = OmegaConf.load(paths.CONFIGS_DIR / registry.kind_path(factory, kind))
            if not OmegaConf.missing_keys(yaml):
                data = OmegaConf.to_container(yaml, resolve=True)
                factory.from_config(cast("dict[str, Any]", data))


def test_import_layers_hold():
    assert lint_imports() == 0

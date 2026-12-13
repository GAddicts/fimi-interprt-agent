"""`fimi-interprt-agent-run`: sample a signal, summarize it and record the run.

Usage:

    fimi-interprt-agent-run                                   # configs/run.yaml
    fimi-interprt-agent-run signal=constant signal.value=2    # Hydra overrides

Writes runs/<run_name>/ with the resolved config, its provenance and summary.json.
"""

import hydra
import rootutils
import structlog
from omegaconf import DictConfig

from nuikit import runs, seeding
from nuikit.errors import cli_boundary
from nuikit.logging import configure_logging

from fimi_interprt_agent import paths
from fimi_interprt_agent.config import MainConfig
from fimi_interprt_agent.signals.base import SignalFactory
from fimi_interprt_agent.stats import report, summary

# Loads .env and sets PROJECT_ROOT for ${oc.env:...} in configs.
rootutils.setup_root(__file__, indicator=".project-root")

log = structlog.stdlib.get_logger()


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="run")
@cli_boundary
def main(dict_cfg: DictConfig) -> None:
    cfg = MainConfig.from_hydra(dict_cfg)
    configure_logging(level=cfg.log_level, fmt=cfg.log_format)
    rng = seeding.seed_everything(cfg.seed, deterministic=cfg.deterministic)
    signal = SignalFactory.from_config(cfg.signal)
    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    result = summary.summarize(signal.sample(cfg.samples, rng=rng))
    report.write(result, run_dir)
    log.info("run_finished", run_dir=str(run_dir), signal=signal.kind, mean=result.mean)

"""`fimi-interprt-agent-compare-readers`: ask one decider if messages state narratives.

Usage:

    fimi-interprt-agent-compare-readers stored_run_dir=PATH run_name=constant-states
    fimi-interprt-agent-compare-readers stored_run_dir=PATH run_name=unrelated
        decider.answer=unrelated 'against=[constant-states]'    # one line

Writes runs/RUN_NAME/ with the resolved config, its provenance, verdicts.parquet
and agreement.json, which compares this run with each run named in `against`.
"""

import logging
from collections import Counter

import click
import hydra
import rootutils
import structlog
from omegaconf import DictConfig

from nuikit import runs, seeding
from nuikit.errors import ConfigError, DataError, cli_boundary
from nuikit.logging import configure_logging

from fimi_interprt_agent import paths
from fimi_interprt_agent.config import CompareReadersConfig
from fimi_interprt_agent.evaluation.comparison import agreement, questions, report
from fimi_interprt_agent.evaluation.stored_runs import loading
from fimi_interprt_agent.pipeline.models.decisions.base import (
    DeciderFactory,
    DecisionFailed,
    DecisionRefused,
)

# Loads .env and sets PROJECT_ROOT for ${oc.env:...} in configs.
rootutils.setup_root(__file__, indicator=".project-root")

log = structlog.stdlib.get_logger()


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="compare_readers")
@cli_boundary
def main(dict_cfg: DictConfig) -> None:
    cfg = CompareReadersConfig.from_hydra(dict_cfg)
    configure_logging(level=cfg.log_level, fmt=cfg.log_format)
    # The HTTP client logs every request; nuikit has no hook for third-party loggers.
    if cfg.log_level != "debug":
        for name in ("httpx", "httpx2"):
            logging.getLogger(name).setLevel(logging.WARNING)
    rng = seeding.seed_everything(cfg.seed, deterministic=cfg.deterministic)
    stored = loading.load(cfg.stored_run_dir)
    items = questions.build(
        stored,
        n_clusters=cfg.n_clusters,
        members_per_cluster=cfg.members_per_cluster,
        outside_per_cluster=cfg.outside_per_cluster,
        text=cfg.text,
        rng=rng,
    )
    if not items:
        raise DataError(
            f"no cluster in {cfg.stored_run_dir} has a narrative and a message with "
            "text; point stored_run_dir at another stored run"
        )
    item_ids = {item.id for item in items}
    earlier = {name: report.read(paths.RUNS_DIR / name) for name in cfg.against}
    for name, verdicts in earlier.items():
        if item_ids.isdisjoint(verdict.item_id for verdict in verdicts):
            raise DataError(
                f"run {name} shares no item with this run; compare runs made with "
                "the same stored_run_dir, seed and sample sizes"
            )
    decider = DeciderFactory.from_config(cfg.decider)
    try:
        decider.decide(items[0].state, items[0].question)
    except DecisionFailed as err:
        raise ConfigError(
            f"the {decider.kind} decider gave no answer to a first item: "
            f"{err.reason}; check the decider settings, its server or credentials"
        ) from err
    except DecisionRefused:
        pass  # A refusal of one item says nothing about the others.

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    results = report.ask(decider, items, concurrency=cfg.concurrency)
    summary = agreement.summarize(results)
    comparisons = {
        name: agreement.compare(results, verdicts) for name, verdicts in earlier.items()
    }
    report.write(results, summary=summary, comparisons=comparisons, run_dir=run_dir)
    log.info(
        "compare_readers_finished",
        run_dir=str(run_dir),
        decider=decider.kind,
        items=len(items),
        answered=summary.answered,
    )

    origins = Counter(item.origin for item in items)
    click.echo(
        f"{len(items)} items ({origins['member']} member, {origins['outside']} "
        f"outside): {summary.answered} answered, {summary.refused} refused, "
        f"{summary.failed} failed"
    )
    for name, comparison in comparisons.items():
        click.echo(
            f"against {name}: {comparison.shared} shared items, same answer "
            f"{_number(comparison.same_answer_share)}, "
            f"kappa {_number(comparison.kappa)}"
        )
    click.echo(f"results in {run_dir}")


def _number(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.2f}"

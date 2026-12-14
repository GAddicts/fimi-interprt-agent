"""`fimi-interprt-agent-match-narratives`: find the messages that state each narrative.

Usage:

    fimi-interprt-agent-match-narratives narratives=PATH messages=PATH
        decider@system_one=systemone system_one.model=MODEL run_name=trial    # one line

Writes runs/RUN_NAME/ with the resolved config, its provenance, assignments.parquet
and summary.json.
"""

import logging
import time

import click
import hydra
import rootutils
import structlog
from omegaconf import DictConfig

from nuikit import runs, seeding
from nuikit.errors import ConfigError, DataError, cli_boundary
from nuikit.logging import configure_logging

from fimi_interprt_agent import paths
from fimi_interprt_agent.config import MatchNarrativesConfig
from fimi_interprt_agent.pipeline.models.decisions import asking
from fimi_interprt_agent.pipeline.models.decisions.base import (
    DeciderFactory,
    DecisionFailed,
    DecisionRefused,
)
from fimi_interprt_agent.pipeline.models.decisions.questions import states_question
from fimi_interprt_agent.pipeline.steps.support import loop, report, steps
from fimi_interprt_agent.pipeline.steps.support.steps import Unit

# Loads .env and sets PROJECT_ROOT for ${oc.env:...} in configs.
rootutils.setup_root(__file__, indicator=".project-root")

log = structlog.stdlib.get_logger()


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="match_narratives")
@cli_boundary
def main(dict_cfg: DictConfig) -> None:
    cfg = MatchNarrativesConfig.from_hydra(dict_cfg)
    configure_logging(level=cfg.log_level, fmt=cfg.log_format)
    # The HTTP clients log every request; nuikit has no hook for third-party loggers.
    if cfg.log_level != "debug":
        for name in ("httpx", "httpx2"):
            logging.getLogger(name).setLevel(logging.WARNING)
    seeding.seed_everything(cfg.seed, deterministic=cfg.deterministic)
    candidates = report.read_narratives(
        cfg.narratives,
        id_column=cfg.narrative_id_column,
        sentence_column=cfg.sentence_column,
    )
    texts = report.read_messages(
        cfg.messages,
        id_column=cfg.message_id_column,
        text_column=cfg.text_column,
        limit=cfg.limit_messages,
    )
    if not candidates or not texts:
        raise DataError(
            "no narrative or no message to match; check narratives and messages"
        )
    units = [Unit(message_id, (message_id,)) for message_id in texts]
    estimate = steps.estimate_decisions(
        len(candidates), steps.passage_count(units, texts, settings=cfg.support)
    )
    steps.check_decisions(estimate, settings=cfg.support)
    system_one = DeciderFactory.from_config(cfg.system_one)
    first = next(iter(texts.values()))[: cfg.support.passage_chars]
    try:
        system_one.decide_all(first, [states_question(candidates[0].sentence)])
    except DecisionFailed as err:
        raise ConfigError(
            f"the system_one decider gave no answer to a first question: "
            f"{err.reason}; check the system_one settings, its server or credentials"
        ) from err
    except DecisionRefused:
        pass  # A refusal of one question says nothing about the others.

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    start_s = time.perf_counter()
    log.info("matching_started", decisions=estimate)
    assignments = loop.assign(
        candidates,
        units,
        texts,
        decider=system_one,
        settings=cfg.support,
        concurrency=cfg.concurrency,
    )
    asking.check_failed(
        sum(a.failed for a in assignments),
        sum(a.decisions for a in assignments),
        phase="matching narratives against messages",
        max_share=cfg.max_failed_share,
    )
    summary = steps.summarise_match(
        assignments,
        narratives=[c.id for c in candidates],
        messages=len(texts),
        elapsed_s=time.perf_counter() - start_s,
    )
    report.write_assignments(
        assignments,
        {u.representative_id: u.members for u in units},
        run_dir / report.ASSIGNMENTS_FILE,
    )
    report.write_summary(summary, run_dir)
    log.info(
        "match_narratives_finished",
        run_dir=str(run_dir),
        system_one=system_one.kind,
        decisions=summary.decisions,
        elapsed_s=round(summary.elapsed_s, 1),
    )

    supported = sum(n > 0 for n in summary.supporting.values())
    rate = summary.decisions_per_s
    click.echo(
        f"{summary.narratives} narratives against {summary.messages} messages: "
        f"{supported} stated by at least one message"
    )
    click.echo(
        f"{summary.decisions} System 1 decisions ({summary.decisions_unanswered} "
        f"pairs unanswered), {'undefined' if rate is None else f'{rate:.1f}'} per "
        f"second, {summary.elapsed_s:.0f} s"
    )
    click.echo(f"results in {run_dir}")

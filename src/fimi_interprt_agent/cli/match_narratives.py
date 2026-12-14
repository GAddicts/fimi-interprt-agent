"""`fimi-interprt-agent-match-narratives`: find the messages that state each narrative.

Usage:

    fimi-interprt-agent-match-narratives narratives=PATH messages=PATH
        decider@system_one=systemone system_one.model=MODEL run_name=trial    # one line

Writes runs/RUN_NAME/ with the resolved config, its provenance, assignments.parquet
and summary.json.
"""

import logging
import time
from collections.abc import Mapping, Sequence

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
from fimi_interprt_agent.pipeline.steps.support.steps import Candidate, Unit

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
    groups = _groups(cfg, candidates, texts)
    units = [u for _, group_units in groups for u in group_units]
    counts = steps.passage_counts(units, texts, settings=cfg.support)
    estimate = sum(
        steps.estimate_decisions(len(cs), counts[u.representative_id])
        for cs, group_units in groups
        for u in group_units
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
    assignments = loop.assign_groups(
        groups,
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
        messages=len(units),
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


def _groups(
    cfg: MatchNarrativesConfig,
    candidates: Sequence[Candidate],
    texts: Mapping[str, str],
) -> list[tuple[list[Candidate], list[Unit]]]:
    """Return the candidates to ask about each message: all, or those `pairs` lists.

    Raises:
        DataError: The pairs table names a narrative that is not in narratives,
            or, with every message read, a message that is not in messages.
    """
    if cfg.pairs is None:
        return [(list(candidates), [Unit(m, (m,)) for m in texts])]
    pairs = report.read_pairs(
        cfg.pairs,
        narrative_column=cfg.pairs_narrative_column,
        message_column=cfg.pairs_message_column,
    )
    known = {c.id for c in candidates}
    unknown = sorted({n for n, _ in pairs if n not in known})
    if unknown:
        raise DataError(
            f"{cfg.pairs} names {len(unknown)} narratives not in {cfg.narratives}, "
            f"such as {unknown[0]}; fix pairs or narratives"
        )
    missing = sorted({m for _, m in pairs if m not in texts})
    if missing and cfg.limit_messages is None:
        raise DataError(
            f"{cfg.pairs} names {len(missing)} messages not in {cfg.messages}, such "
            f"as {missing[0]}; fix pairs or messages"
        )
    kept = [(n, m) for n, m in pairs if m in texts]
    if not kept:
        raise DataError(
            f"no pair of {cfg.pairs} names a message read; raise limit_messages or "
            "fix pairs"
        )
    return steps.pair_groups(kept, candidates)

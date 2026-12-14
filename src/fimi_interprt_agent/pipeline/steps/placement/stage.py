"""The placement stage every command shares: draw samples and families, place, write."""

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import structlog
from attrs import frozen

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.inputs.index.search import MessageIndex
from fimi_interprt_agent.pipeline.inputs.manifests import loading as manifest_loading
from fimi_interprt_agent.pipeline.inputs.manifests.schema import Manifest
from fimi_interprt_agent.pipeline.inputs.taxonomies.schema import Taxonomy
from fimi_interprt_agent.pipeline.models.decisions import asking
from fimi_interprt_agent.pipeline.models.decisions.base import Decider
from fimi_interprt_agent.pipeline.steps.placement import loop, report, steps
from fimi_interprt_agent.pipeline.steps.placement.steps import (
    Placement,
    PlacementConfig,
)
from fimi_interprt_agent.pipeline.steps.sampling import families, sets
from fimi_interprt_agent.pipeline.steps.sampling.families import Family
from fimi_interprt_agent.pipeline.steps.sampling.sets import SamplingConfig

log = structlog.stdlib.get_logger()


@frozen
class Prepared:
    """What placing reads, drawn before any call.

    `samples` holds each cluster's texts for the noise and subtopic questions;
    `families` maps each cluster to its duplicate families, and None to the
    families of the messages in no cluster when they are read.
    """

    cluster_ids: tuple[str, ...]
    samples: Mapping[str, Sequence[str]]
    families: Mapping[str | None, Sequence[Family]]


@frozen
class Placed:
    """A placement stage's placements, its figures and its times."""

    placements: tuple[Placement, ...]
    summary: steps.Summary
    read_elapsed_s: float
    elapsed_s: float


def prepare(
    manifest: Manifest,
    index: MessageIndex,
    texts: Mapping[str, str],
    cluster_ids: Sequence[str],
    *,
    sampling: SamplingConfig,
    placement: PlacementConfig,
    seed: int,
    read_unclustered: bool,
) -> Prepared:
    """Return each cluster's sample and families, and those of messages in no cluster.

    A cluster too small for a reading set is sampled from its first members.
    Messages in no cluster are read only with `read_unclustered`, whatever
    `cluster_ids` holds.
    """
    count = placement.messages_per_cluster
    samples: dict[str, list[str]] = {}
    found: dict[str | None, Sequence[Family]] = {}
    for cid in cluster_ids:
        drawn = sets.draw(
            index, texts, cid, settings=sampling, rng=sets.cluster_rng(seed, cid)
        )
        ids = drawn.reading or search.members(index, cid)
        samples[cid] = [texts[message_id] for message_id in ids[:count]]
        found[cid] = families.group(
            index, texts, cid, duplicate_similarity=sampling.duplicate_similarity
        )
    if read_unclustered:
        alone = manifest_loading.unclustered(manifest)
        if alone:
            found[None] = families.group_texts(alone, texts)
    return Prepared(tuple(cluster_ids), samples, found)


def place(
    prepared: Prepared,
    texts: Mapping[str, str],
    *,
    taxonomy: Taxonomy,
    system_one: Decider[Any],
    system_two: Decider[Any] | None,
    settings: PlacementConfig,
    concurrency: int,
    max_failed_share: float,
    run_dir: Path,
) -> Placed:
    """Read every family, place every cluster and write the tables into `run_dir`.

    Raises:
        DecisionsFailedError: More than `max_failed_share` of the reading's
            decisions failed; nothing is written.
    """
    start_s = time.perf_counter()
    log.info(
        "members_reading",
        clusters=len(prepared.cluster_ids),
        families=sum(len(f) for k, f in prepared.families.items() if k is not None),
        unclustered_families=len(prepared.families.get(None, ())),
    )
    readings = loop.read_members(
        prepared.families,
        texts,
        taxonomy=taxonomy,
        system_one=system_one,
        with_examples=settings.with_examples,
        passage_chars=settings.passage_chars,
        concurrency=concurrency,
    )
    read_elapsed_s = time.perf_counter() - start_s
    asking.check_failed(
        sum(r.failed for r in readings.values()),
        sum(r.calls for r in readings.values()),
        phase="reading the topics of members and of messages in no cluster",
        max_share=max_failed_share,
    )
    placements = []
    for cid in prepared.cluster_ids:
        placement = loop.place_cluster(
            cid,
            readings[cid],
            sample=prepared.samples[cid],
            texts=texts,
            taxonomy=taxonomy,
            system_one=system_one,
            system_two=system_two,
            settings=settings,
            concurrency=concurrency,
        )
        log.info(
            "cluster_placed",
            cluster_id=cid,
            outcome=placement.outcome,
            answered_by=placement.answered_by,
            on_topic_count=placement.on_topic_count,
        )
        placements.append(placement)
    summary = report.write(
        placements,
        [m for cid in prepared.cluster_ids for m in readings[cid].messages],
        run_dir,
        read_elapsed_s=read_elapsed_s,
        unclustered=readings[None].messages if None in readings else (),
    )
    return Placed(
        placements=tuple(placements),
        summary=summary,
        read_elapsed_s=read_elapsed_s,
        elapsed_s=time.perf_counter() - start_s,
    )

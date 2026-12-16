"""Schemas of the entry configs; `make configs` mirrors them to configs/defaults/."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    Field,
    NonNegativeInt,
    PositiveInt,
    SerializeAsAny,
    field_validator,
)

from nuikit.config import Schema
from nuikit.configgen import ConfigFile
from nuikit.logging import LogFormat, LogLevel
from nuikit.registry import KindConfig

from fimi_interprt_agent.pipeline.models.decisions.base import (
    DeciderConfig,
    DeciderFactory,
)
from fimi_interprt_agent.pipeline.models.embedders.base import (
    EmbedderConfig,
    EmbedderFactory,
)
from fimi_interprt_agent.pipeline.models.stores.base import StoreConfig, StoreFactory
from fimi_interprt_agent.pipeline.models.writers.base import WriterConfig, WriterFactory
from fimi_interprt_agent.pipeline.steps.evidence.steps import EvidenceConfig
from fimi_interprt_agent.pipeline.steps.naming.chunks import ChunkNamingConfig
from fimi_interprt_agent.pipeline.steps.naming.steps import NamingConfig
from fimi_interprt_agent.pipeline.steps.placement.steps import PlacementConfig
from fimi_interprt_agent.pipeline.steps.sampling.sets import SamplingConfig
from fimi_interprt_agent.pipeline.steps.summary.steps import SummaryConfig
from fimi_interprt_agent.pipeline.steps.support.steps import (
    AssignConfig,
    ReadConfig,
    SupportConfig,
)
from fimi_interprt_agent.pipeline.steps.tracing.steps import TraceConfig


class EntryConfig(Schema):
    """Settings of how a run starts, shared by every entry config."""

    run_name: str = Field(
        default="${now:%Y-%m-%d_%H-%M-%S}", description="directory under runs/"
    )
    seed: NonNegativeInt = 42
    deterministic: bool = Field(
        default=False, description="true: deterministic torch kernels, slower"
    )
    log_level: LogLevel = Field(default="info", description="debug|info|warning|error")
    log_format: LogFormat = Field(
        default="auto",
        description="auto|console|json; auto: console in a terminal, JSON otherwise",
    )


class MainConfig(EntryConfig):
    """Entry config of `fimi-interprt-agent-run` (configs/run.yaml)."""


class CompareReadersConfig(EntryConfig):
    """Entry config of `fimi-interprt-agent-compare-readers`."""

    stored_run_dir: Path = Field(description="five parquet tables of a stored run")
    n_clusters: PositiveInt = Field(
        default=40, description="clusters drawn at random among those with a narrative"
    )
    text: Literal["original", "translated"] = Field(
        default="original",
        description="original|translated",
    )
    members_per_cluster: PositiveInt = 15
    outside_per_cluster: NonNegativeInt = Field(
        default=15, description="messages of other clusters asked about this one"
    )
    concurrency: PositiveInt = 4
    against: list[str] = Field(
        default=[], description="earlier runs under runs/ to compare verdicts with"
    )
    # SerializeAsAny keeps the kind's own fields in the run's config.yaml.
    decider: SerializeAsAny[DeciderConfig]

    @field_validator("decider", mode="before")
    @classmethod
    def _decider_by_kind(cls, data: Mapping[str, Any] | KindConfig) -> KindConfig:
        return DeciderFactory.validate(data)


class SampleConfig(EntryConfig):
    """Entry config of `fimi-interprt-agent-sample`."""

    manifest: Path
    root: Path | None = Field(
        default=None,
        description="folder the manifest's files must lie in; null: the project root",
    )
    sampling: SamplingConfig = SamplingConfig()


class NameClustersConfig(EntryConfig):
    """Entry config of `fimi-interprt-agent-name-clusters`."""

    manifest: Path
    root: Path | None = Field(
        default=None,
        description="folder the manifest's files must lie in; null: the project root",
    )
    placements_dir: Path | None = Field(
        default=None,
        description="a place-clusters run folder: dropped clusters are skipped, only "
        "on-topic members read, a topic's clusters share their candidates, and its "
        "on-topic messages in no cluster are compared with its selected ones; null: "
        "each cluster alone with all its members, messages in no cluster unread",
    )
    sampling: SamplingConfig = SamplingConfig()
    naming: NamingConfig = NamingConfig()
    support: SupportConfig = SupportConfig()
    concurrency: PositiveInt = Field(default=32, description="System 1 calls at once")
    max_failed_share: float = Field(
        default=0.02,
        ge=0,
        le=1,
        description="a run stops before writing results when more of one reading "
        "phase's System 1 decisions failed than this share",
    )
    limit_clusters: PositiveInt | None = Field(
        default=None, description="name only the first N clusters by id; null: all"
    )
    # SerializeAsAny keeps the kind's own fields in the run's config.yaml.
    decider: SerializeAsAny[DeciderConfig]
    # System 2, `decider@system_two=KIND`; built only with support.confirm.
    system_two: SerializeAsAny[DeciderConfig]
    writer: SerializeAsAny[WriterConfig]

    @field_validator("decider", "system_two", mode="before")
    @classmethod
    def _decider_by_kind(cls, data: Mapping[str, Any] | KindConfig) -> KindConfig:
        return DeciderFactory.validate(data)

    @field_validator("writer", mode="before")
    @classmethod
    def _writer_by_kind(cls, data: Mapping[str, Any] | KindConfig) -> KindConfig:
        return WriterFactory.validate(data)


class PlaceClustersConfig(EntryConfig):
    """Entry config of `fimi-interprt-agent-place-clusters`."""

    manifest: Path
    root: Path | None = Field(
        default=None,
        description="folder the manifest's files must lie in; null: the project root",
    )
    taxonomy: Path
    sampling: SamplingConfig = SamplingConfig()
    placement: PlacementConfig = PlacementConfig()
    concurrency: PositiveInt = Field(default=32, description="System 1 calls at once")
    max_failed_share: float = Field(
        default=0.02,
        ge=0,
        le=1,
        description="a run stops before writing results when more of one reading "
        "phase's System 1 decisions failed than this share",
    )
    limit_clusters: PositiveInt | None = Field(
        default=None, description="place only the first N clusters by id; null: all"
    )
    read_unclustered: bool = Field(
        default=True,
        description="true: System 1 also answers the topic question for every "
        "message in no cluster, whatever limit_clusters; it never changes a "
        "cluster's placement",
    )
    # Two deciders of one group: `decider@system_one=KIND` selects each.
    # SerializeAsAny keeps the kind's own fields in the run's config.yaml.
    system_one: SerializeAsAny[DeciderConfig]
    system_two: SerializeAsAny[DeciderConfig]

    @field_validator("system_one", "system_two", mode="before")
    @classmethod
    def _decider_by_kind(cls, data: Mapping[str, Any] | KindConfig) -> KindConfig:
        return DeciderFactory.validate(data)


class MatchNarrativesConfig(EntryConfig):
    """Entry config of `fimi-interprt-agent-match-narratives`."""

    narratives: Path = Field(
        description="parquet table; every row is matched, whatever its "
        "name-clusters status"
    )
    narrative_id_column: str = "id"
    sentence_column: str = "sentence"
    messages: Path = Field(description="parquet table")
    message_id_column: str = "id"
    text_column: str = "text"
    limit_messages: PositiveInt | None = Field(
        default=None,
        description="match only the first N messages of the table; null: all",
    )
    pairs: Path | None = Field(
        default=None,
        description="parquet table of the narrative and message pairs to ask, such "
        "as an embedding shortlist; pairs of messages past limit_messages are "
        "dropped; null: every narrative with every message",
    )
    pairs_narrative_column: str = "narrative_id"
    pairs_message_column: str = "message_id"
    support: AssignConfig = AssignConfig()
    concurrency: PositiveInt = Field(default=32, description="System 1 calls at once")
    max_failed_share: float = Field(
        default=0.02,
        ge=0,
        le=1,
        description="a run stops before writing results when more of one reading "
        "phase's System 1 decisions failed than this share",
    )
    # SerializeAsAny keeps the kind's own fields in the run's config.yaml.
    system_one: SerializeAsAny[DeciderConfig]
    # Built only with support.confirm.
    system_two: SerializeAsAny[DeciderConfig]

    @field_validator("system_one", "system_two", mode="before")
    @classmethod
    def _decider_by_kind(cls, data: Mapping[str, Any] | KindConfig) -> KindConfig:
        return DeciderFactory.validate(data)


class InterpretConfig(EntryConfig):
    """Entry config of `fimi-interprt-agent-interpret`."""

    manifest: Path
    root: Path | None = Field(
        default=None,
        description="folder the manifest's files must lie in; null: the project root",
    )
    taxonomy: Path = Field(description="read only when placement runs")
    placements_dir: Path | None = Field(
        default=None,
        description="a place-clusters or interpret run folder whose placements are "
        "copied instead of placing again; null: place",
    )
    narratives_dir: Path | None = Field(
        default=None,
        description="a name-clusters or interpret run folder whose narratives are "
        "copied; only confirmation (with support.confirm), evidence and summary "
        "run; an interpret run's placements are copied too unless placements_dir "
        "is set; null: place and name",
    )
    sampling: SamplingConfig = SamplingConfig()
    placement: PlacementConfig = PlacementConfig()
    naming: NamingConfig = NamingConfig()
    chunk_naming: ChunkNamingConfig = ChunkNamingConfig()
    support: SupportConfig = SupportConfig()
    evidence: EvidenceConfig = EvidenceConfig()
    summary: SummaryConfig = SummaryConfig()
    concurrency: PositiveInt = Field(default=32, description="System 1 calls at once")
    max_failed_share: float = Field(
        default=0.02,
        ge=0,
        le=1,
        description="the run stops when more than this share of one phase's "
        "System 1 decisions failed, per topic in naming; the failing stage writes "
        "nothing, earlier stages' tables stay",
    )
    limit_clusters: PositiveInt | None = Field(
        default=None,
        description="place and name only the first N clusters by id; null: all",
    )
    read_unclustered: bool = Field(
        default=True,
        description="true: placement also answers the topic question for every "
        "message in no cluster, whatever limit_clusters, and naming compares those "
        "on a topic with its selected narratives; they never change a placement. "
        "Ignored with placements_dir or narratives_dir: naming uses the copied run's",
    )
    # Two deciders of one group: `decider@system_one=KIND` selects each.
    # SerializeAsAny keeps the kind's own fields in the run's config.yaml.
    system_one: SerializeAsAny[DeciderConfig]
    system_two: SerializeAsAny[DeciderConfig]
    writer: SerializeAsAny[WriterConfig]
    # Built only with chunk_naming.enabled: embeds the candidates' sentences.
    embedder: SerializeAsAny[EmbedderConfig]

    @field_validator("system_one", "system_two", mode="before")
    @classmethod
    def _decider_by_kind(cls, data: Mapping[str, Any] | KindConfig) -> KindConfig:
        return DeciderFactory.validate(data)

    @field_validator("writer", mode="before")
    @classmethod
    def _writer_by_kind(cls, data: Mapping[str, Any] | KindConfig) -> KindConfig:
        return WriterFactory.validate(data)

    @field_validator("embedder", mode="before")
    @classmethod
    def _embedder_by_kind(cls, data: Mapping[str, Any] | KindConfig) -> KindConfig:
        return EmbedderFactory.validate(data)


class TracePostsConfig(EntryConfig):
    """Entry config of `fimi-interprt-agent-trace-posts`."""

    run_dir: Path = Field(
        description="an interpret or name-clusters run folder, whose "
        "narratives.parquet and assignments.parquet are read"
    )
    trace: TraceConfig = TraceConfig()
    support: ReadConfig = ReadConfig()
    concurrency: PositiveInt = Field(default=32, description="System 1 calls at once")
    max_failed_share: float = Field(
        default=0.02,
        ge=0,
        le=1,
        description="a run stops before writing results when more of its System 1 "
        "decisions failed than this share",
    )
    # SerializeAsAny keeps the kind's own fields in the run's config.yaml.
    system_one: SerializeAsAny[DeciderConfig]
    # Embeds each narrative's sentence in the space of the store's vectors.
    embedder: SerializeAsAny[EmbedderConfig]
    store: SerializeAsAny[StoreConfig]

    @field_validator("system_one", mode="before")
    @classmethod
    def _decider_by_kind(cls, data: Mapping[str, Any] | KindConfig) -> KindConfig:
        return DeciderFactory.validate(data)

    @field_validator("embedder", mode="before")
    @classmethod
    def _embedder_by_kind(cls, data: Mapping[str, Any] | KindConfig) -> KindConfig:
        return EmbedderFactory.validate(data)

    @field_validator("store", mode="before")
    @classmethod
    def _store_by_kind(cls, data: Mapping[str, Any] | KindConfig) -> KindConfig:
        return StoreFactory.validate(data)


GENERATED = (
    ConfigFile("defaults/run.yaml", MainConfig),
    ConfigFile(
        "defaults/compare_readers.yaml", CompareReadersConfig, groups=("decider",)
    ),
    ConfigFile("defaults/sample.yaml", SampleConfig),
    ConfigFile(
        "defaults/name_clusters.yaml",
        NameClustersConfig,
        groups=("decider", "system_two", "writer"),
    ),
    ConfigFile(
        "defaults/place_clusters.yaml",
        PlaceClustersConfig,
        groups=("system_one", "system_two"),
    ),
    ConfigFile(
        "defaults/match_narratives.yaml",
        MatchNarrativesConfig,
        groups=("system_one", "system_two"),
    ),
    ConfigFile(
        "defaults/interpret.yaml",
        InterpretConfig,
        groups=("system_one", "system_two", "writer", "embedder"),
    ),
    ConfigFile(
        "defaults/trace_posts.yaml",
        TracePostsConfig,
        groups=("system_one", "embedder", "store"),
    ),
)

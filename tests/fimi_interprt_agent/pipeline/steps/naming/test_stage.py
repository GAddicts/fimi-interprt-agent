"""The naming stage forms scopes, checkpoints each one named and resumes from them."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
from attrs import define, field

from nuikit.errors import ConfigError, DataError

from fimi_interprt_agent.pipeline.inputs.index import search
from fimi_interprt_agent.pipeline.models.decisions.base import (
    Decider,
    DeciderConfig,
    Decision,
    Question,
)
from fimi_interprt_agent.pipeline.models.writers.base import (
    Writer,
    WriterConfig,
    WriteRequest,
    Written,
)
from fimi_interprt_agent.pipeline.steps.naming import stage
from fimi_interprt_agent.pipeline.steps.naming.steps import (
    NamingConfig,
    Placements,
    Prompt,
    Prompts,
)
from fimi_interprt_agent.pipeline.steps.sampling.sets import SamplingConfig
from fimi_interprt_agent.pipeline.steps.support.steps import SupportConfig, Unit

IDS = [f"{c}{i}" for c in "abc" for i in range(3)]
WORDS = {"a": "alpha", "b": "beta", "c": "gamma"}
TEXTS = {i: f"{WORDS[i[0]]} {i}" for i in IDS} | {"x0": "text x0"}
# Clusters a and b point one way, c the other, nearer b; no two texts are duplicates.
ANGLES = np.radians([0, 45, 90, 5, 50, 95, 110, 140, 170])
VECTORS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1)
INDEX = search.build(IDS, VECTORS, [i[0] for i in IDS])
PROMPTS = Prompts(propose=Prompt("propose", "propose", "p1"), attribution=())
NAMING = NamingConfig(min_words=1, length_retries=0, rounds=1)
SUPPORT = SupportConfig(min_support_texts=1, min_gain=1, generic_share=1.0)


class CrashError(Exception):
    """The process dies in the middle of a scope."""


@define
class KeywordDecider(Decider[DeciderConfig]):
    """Decider that says a text states a narrative when they share a word.

    It keeps every text it is asked about and raises `CrashError` on one holding
    `crash_on`.
    """

    crash_on: str | None = None
    states: list[str] = field(factory=list)

    def decide(self, state: str, question: Question) -> Decision:
        self.states.append(state)
        if self.crash_on is not None and self.crash_on in state:
            raise CrashError
        if question.name == "kind":
            answer = "framing"
        else:
            sentence = question.instructions.split('"')[1]
            shared = set(sentence.split()) & set(state.split())
            answer = "states" if shared else "unrelated"
        probabilities = {name: float(name == answer) for name in question.answers}
        return Decision(answer, probabilities, 1.0, input_tokens=1, output_tokens=1)


@define
class EchoWriter(Writer[WriterConfig]):
    """Writer that proposes the first word of the shown texts, and keeps requests."""

    requests: list[WriteRequest] = field(factory=list)

    def write(self, request: WriteRequest) -> Written:
        self.requests.append(request)
        firsts = [
            line for line in request.user.splitlines() if line and line[0] != "<"
        ][:-1]
        claims = sorted({line.split()[0] for line in firsts})[:1]
        return Written({"narratives": claims}, input_tokens=4, output_tokens=2)


def _prepare(placements=None, naming=NAMING, support=SUPPORT) -> stage.Prepared:
    return stage.prepare(
        INDEX,
        TEXTS,
        ["a", "b", "c"],
        placements=placements,
        sampling=SamplingConfig(),
        naming=naming,
        support=support,
        prompts=PROMPTS,
        writer_model="echo",
        decider_model="keyword",
        seed=0,
    )


def _name(run_dir, *, naming=NAMING, writer=None, decider=None) -> stage.Named:
    run_dir.mkdir(parents=True, exist_ok=True)
    return stage.name(
        _prepare(naming=naming),
        INDEX,
        TEXTS,
        {},
        writer=writer or EchoWriter(WriterConfig(kind="echo")),
        decider=decider or KeywordDecider(DeciderConfig(kind="keyword")),
        prompts=PROMPTS,
        naming=naming,
        support=SUPPORT,
        with_sources=False,
        concurrency=1,
        max_failed_share=1.0,
        run_dir=run_dir,
    )


def _interrupted(tmp_path):
    """Return a run folder whose run died in scope b, after scope a."""
    run_dir = tmp_path / "first"
    crashing = KeywordDecider(DeciderConfig(kind="keyword"), crash_on="beta")
    with pytest.raises(CrashError):
        _name(run_dir, decider=crashing)
    return run_dir


@define
class EventLog:
    """Stands for the stage's logger and keeps each event with its fields."""

    events: list[dict] = field(factory=list)

    def info(self, event: str, **fields) -> None:
        self.events.append({"event": event, **fields})


def _resumed(resume_dir, run_dir, monkeypatch, **changes):
    """Name again with `resume_dir`; return every text shown or asked, and the logs."""
    writer = EchoWriter(WriterConfig(kind="echo"))
    decider = KeywordDecider(DeciderConfig(kind="keyword"))
    naming = NAMING.model_copy(update={"resume_dir": resume_dir, **changes})
    logged = EventLog()
    monkeypatch.setattr(stage, "log", logged)
    _name(run_dir, naming=naming, writer=writer, decider=decider)
    asked = [r.user for r in writer.requests] + decider.states
    return asked, logged.events


def _trace(run_dir) -> list[dict]:
    lines = (run_dir / "trace.jsonl").read_text("utf-8").splitlines()
    return [{**json.loads(line), "elapsed_s": None} for line in lines]


def test_a_topics_clusters_get_their_nearest_neighbours_and_its_texts_in_no_cluster():
    unclustered = (Unit("x0", ("x0",)),)
    placements = Placements(
        topics=dict.fromkeys("abc", "t"),
        on_topic=frozenset(IDS),
        unclustered={"t": unclustered},
    )

    (scope,) = _prepare(placements, support=SupportConfig(scope_neighbours=1)).scopes

    assert [(c.cluster_id, c.neighbours) for c in scope.clusters] == [
        ("a", ("b",)),
        ("b", ("a",)),
        ("c", ("b",)),
    ]
    assert scope.unclustered == unclustered


def test_scopes_with_no_member_to_read_are_refused():
    placements = Placements(topics=dict.fromkeys("abc", "t"), on_topic=frozenset())

    with pytest.raises(DataError, match="no cluster named has a member"):
        _prepare(placements)


def test_a_run_interrupted_in_a_scope_leaves_the_scopes_before_it_on_disk(tmp_path):
    run_dir = _interrupted(tmp_path)

    scopes = run_dir / "scopes"
    assert sorted(p.name for p in scopes.iterdir()) == ["a"]
    assert {p.name for p in (scopes / "a").iterdir()} == {
        "narratives.parquet",
        "assignments.parquet",
        "clusters.parquet",
        "trace.jsonl",
        "result.json",
        "scope.json",
    }
    rows = pq.read_table(scopes / "a" / "narratives.parquet").to_pylist()
    assert [(r["scope"], r["sentence"]) for r in rows] == [("a", "alpha")]
    assert json.loads((scopes / "a" / "scope.json").read_text("utf-8"))["scope"] == "a"
    assert not (run_dir / "narratives.parquet").exists()


def test_a_resumed_run_asks_nothing_about_finished_scopes_and_writes_the_same_tables(
    tmp_path, monkeypatch
):
    first = _interrupted(tmp_path)

    asked, logs = _resumed(first, tmp_path / "resumed", monkeypatch)
    _name(tmp_path / "whole")

    assert not any("alpha" in text for text in asked)
    assert any("beta" in text for text in asked)
    assert [e["scope"] for e in logs if e["event"] == "scope_resumed"] == ["a"]
    for name in ("narratives", "assignments", "clusters"):
        resumed = pq.read_table(tmp_path / "resumed" / f"{name}.parquet")
        whole = pq.read_table(tmp_path / "whole" / f"{name}.parquet")
        assert resumed.equals(whole), name
    assert _trace(tmp_path / "resumed") == _trace(tmp_path / "whole")
    assert (tmp_path / "resumed" / "scopes" / "a" / "scope.json").is_file()


def test_a_changed_setting_makes_a_checkpoint_stale_and_its_scope_named_again(
    tmp_path, monkeypatch
):
    first = _interrupted(tmp_path)

    asked, logs = _resumed(
        first, tmp_path / "resumed", monkeypatch, max_calls_per_cluster=5
    )

    assert any("alpha" in text for text in asked)
    stale = [e for e in logs if e["event"] == "scope_checkpoint_stale"]
    assert [(e["scope"], e["keys"]) for e in stale] == [("a", ["naming"])]


def test_a_checkpoint_without_its_scope_file_is_ignored(tmp_path, monkeypatch):
    first = _interrupted(tmp_path)
    (first / "scopes" / "a" / "scope.json").unlink()

    asked, logs = _resumed(first, tmp_path / "resumed", monkeypatch)

    assert any("alpha" in text for text in asked)
    assert not [e for e in logs if e["event"] == "scope_resumed"]


def test_a_missing_resume_folder_is_a_data_error(tmp_path):
    naming = NAMING.model_copy(update={"resume_dir": tmp_path / "none"})

    with pytest.raises(DataError, match=r"naming\.resume_dir"):
        _prepare(naming=naming)


def test_the_decisions_guard_counts_only_the_scopes_still_to_name(tmp_path):
    first = _interrupted(tmp_path)
    done, *rest = _prepare().estimates
    left = sum(e.expected for e in rest)
    support = SUPPORT.model_copy(update={"max_decisions": left})
    naming = NAMING.model_copy(update={"resume_dir": first})

    with pytest.raises(ConfigError, match=r"support\.max_decisions"):
        _prepare(support=support)
    resumed = _prepare(naming=naming, support=support)

    assert done.expected > 0
    assert resumed.resumed == {"a"}
    assert resumed.estimate.expected == left

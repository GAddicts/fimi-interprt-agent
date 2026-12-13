# Contributing

How fimi-interprt-agent is built and how to change it. Using it: [README.md](README.md).

The rules it follows, each with its check and, where it needs one, its reason, live in three places:

- [nuinashco/conventions](https://github.com/nuinashco/conventions/blob/main/GUIDE.md): the rules for every Python
  repo (LAY, ARC, TYP, STY, DOC, ERR, LOG, TST, RDOC, GIT and TOOL, except the IDs below). The `conventions` Claude
  Code plugin carries them as skills, with the `conventions-reviewer` and `descriptions-judge` subagents.
- [nuinashco/nuikit](https://github.com/nuinashco/nuikit/blob/main/docs/guide.md): the rules of the library this
  project builds on (FAM, CFG, ERR-1, ERR-2, LOG-1, LOG-3, RUN-1, RUN-2), carried by the `nuikit` plugin's skills.
- [.claude/rules/](.claude/rules/): the rules of [nuinashco/rnd-template](https://github.com/nuinashco/rnd-template),
  which made this project (LAY-4, LAY-7, ENV-1 to ENV-3, TST-5, RUN-3 to RUN-7, TOOL-3); `copier update` refreshes
  them.

## Architecture

```mermaid
flowchart TD
    subgraph project["fimi_interprt_agent"]
        cli["cli/<br/>one module per console script"]:::side
        config["config.py<br/>entry config schemas"]:::pure
        signals["signals/<br/>family: sources of sample values"]:::pure
        summary["stats/summary.py<br/>summary statistics"]:::pure
        report["stats/report.py<br/>writes summary.json"]:::side
        paths["paths.py<br/>repository paths"]:::side
        storedruns["stored_runs/<br/>loads a stored run's parquet tables"]:::side
        manifests["manifests/<br/>schema.py: manifest format; loading.py: reads, writes, fingerprints"]:::side
        index["index/<br/>search.py: nearest messages; loading.py: builds from a manifest"]:::side
        decisions["decisions/<br/>family: deciders that answer closed questions"]:::side
        questions["comparison/questions.py, verdicts.py, agreement.py<br/>items, verdicts, agreement"]:::pure
        creport["comparison/report.py<br/>asks the decider, writes verdicts and agreement"]:::side
        embedders["embedders/<br/>family: models that embed texts"]:::side
        selection["stored_runs/selection.py<br/>chooses the messages to export"]:::pure
        exporting["stored_runs/exporting.py<br/>writes a stored run as a manifest"]:::side
        sets["sampling/families.py, sets.py, figures.py<br/>duplicate families, sample sets, figures"]:::pure
        sreport["sampling/report.py<br/>reads texts, writes samples and figures"]:::side
        cli --> config --> signals
        cli --> signals
        cli --> report --> summary
        cli --> summary
        cli --> paths
        config --> decisions
        cli --> storedruns
        cli --> questions --> decisions
        questions --> storedruns
        index --> manifests
        cli --> creport --> questions
        creport --> decisions
        config --> embedders
        cli --> embedders
        cli --> selection
        cli --> exporting --> manifests
        exporting --> selection
        config --> sets --> index
        cli --> sets
        cli --> index
        cli --> manifests
        cli --> sreport --> sets
        sreport --> manifests
    end
    nuikit["nuikit<br/>config, configgen, registry, errors,<br/>logging, runs, seeding"]:::kit
    project --> nuikit
    pure["teal: decides, same input same output"]:::pure
    side["rust: acts on files, processes, network"]:::side
    kit["grey: the nuikit library, a dependency"]:::kit
    classDef pure fill:#d9f2ec,stroke:#1b7f6b,color:#0b3d33
    classDef side fill:#f8e3d8,stroke:#b4532a,color:#4a1f0c
    classDef kit fill:#ececec,stroke:#6b6b6b,color:#262626
```

`fimi_interprt_agent` holds this project's code and nothing else. Each seam keeps the two colours apart,
so a dry run can execute the pure half for real.
`stats` shows the split: `summary.py` computes, `report.py` writes; `comparison` repeats it with `questions.py`,
`verdicts.py` and `agreement.py` deciding and `report.py` calling the decider and writing. A `decisions` kind is
effectful (it calls a model), but its request building and reply parsing are pure module functions that the unit
tests cover. `sampling` splits the same way: `families.py`, `sets.py` and `figures.py` decide from an index and a
generator, and `report.py` reads the texts and writes the results. Each cluster draws with its own generator, made
from the seed and a hash of the cluster's id, so clusters drawn in any order get the same sets. An `embedders` kind
that loads a model imports its library at the first `embed` call; the `embeddings` extra in `pyproject.toml` holds
those libraries.

`nuikit` is the library every project from the template builds on: what schemas and families extend, and what an
entry point sets up before it runs. `[tool.uv.sources]` pins its release tag; `copier update` moves the pin when the
template moves to a new release, and fixes go to [nuinashco/nuikit](https://github.com/nuinashco/nuikit). Install
with uv: pip does not read `[tool.uv.sources]` and would look for nuikit and conventions-hooks on PyPI, where they
are not published.

## Import layers

Dependencies point down: `cli` > `config` > `comparison | sampling` >
`decisions | embedders | signals | stats | stored_runs | index` > `manifests` > `paths`. Siblings joined by `|` never import each other, and any layer may import `nuikit`.
The import-linter contract in `pyproject.toml` enforces the order. It is exhaustive, so a new subpackage fails
`make check` until it is placed in `layers`: a domain goes between `config` and `paths`, as a sibling of the domains
it doesn't import or in a layer above them. A standalone subpackage (a proxy, a client) also gets a `forbidden`
contract that keeps it from importing the rest of the package except `paths` (ARC-1).

## Main run

```mermaid
sequenceDiagram
    participant run as cli/run.py
    participant nuikit
    participant signals
    participant stats
    run->>nuikit: MainConfig.from_hydra(cfg) validates the composed config
    run->>nuikit: configure_logging, then seed_everything returns rng
    run->>signals: SignalFactory.from_config(cfg.signal) builds the kind
    run->>nuikit: start_run writes config.yaml and run.json into runs/run_name/
    run->>signals: signal.sample(cfg.samples, rng=rng)
    run->>stats: summary.summarize(values)
    run->>stats: report.write(result, run_dir) writes summary.json
```

## Repository layout

```text
configs/                  Hydra YAML; generated files say so in their first line
  run.yaml                entry config of fimi-interprt-agent-run: picks groups, holds this repo's choices
  compare_readers.yaml    entry config of fimi-interprt-agent-compare-readers
  defaults/<command>.yaml every setting of a command's schema with its default (generated)
  signal/<kind>.yaml      each signal kind with its defaults, selected by signal=<kind> (generated)
  decider/<kind>.yaml     each decider kind with its defaults, selected by decider=<kind> (generated)
  embedder/<kind>.yaml    each embedder kind with its defaults, selected by embedder=<kind> (generated)
  import_stored_run.yaml, sample.yaml  entry configs of the two commands of the same names
  hydra/default.yaml      a run gets no Hydra files; the app writes runs/
src/fimi_interprt_agent/
  cli/                    one module per console script: the composition roots
  config.py               entry config schemas + GENERATED (files `make configs` writes)
  signals/                example family: base.py, one module per kind in items/
  stats/                  example domain: summary.py decides, report.py writes
  stored_runs/            stored run of the old pipeline: model.py holds the records, loading.py reads the parquet tables, selection.py chooses the messages to export, exporting.py writes them as a manifest
  decisions/              family: deciders that answer a closed question about a text (constant, systemone, anthropic)
  comparison/             compare readers: questions.py builds items, agreement.py compares, report.py asks and writes
  manifests/              manifest of a clustering run: schema.py is the format, loading.py reads, writes and fingerprints it
  index/                  nearest-message search: search.py is pure numpy, loading.py builds the index from a manifest
  embedders/              family: models that embed texts (hashing, sentence_transformers)
  sampling/               a cluster's sets: families.py groups duplicates, sets.py draws, figures.py sums up, report.py writes
  paths.py                repository paths, from the .project-root marker
tests/                    mirrors src/ module by module
  test_invariants.py      configs compose and are fresh, kinds build, import layers hold
  integration/            end to end, `-m integration`
scripts/                  exploratory or one-time runnables, never imported; rerun ones become cli/ commands
notebooks/                exploration only, outputs stripped; reference/ for third-party notebooks
.claude/                  settings.json enables the plugins; rules/ holds the template's rules
docs/                     product spec and its HTML page
runs/ data/               gitignored
```

## Families

A family is a concept with several implementations chosen by a config `kind`. The `nuikit` plugin's `add-family` and
`add-family-item` skills walk through adding one.

```text
src/fimi_interprt_agent/signals/
  base.py        Signal (attrs ABC), SignalConfig, SignalFactory (config_group = "signal")
  items/
    __init__.py  import_submodules(__name__)
    constant.py  @SignalFactory.register("constant") above @define
    gaussian.py  @SignalFactory.register("gaussian") above @define
```

```python
class GaussianSignalConfig(SignalConfig):
    """Settings of the `gaussian` signal."""

    mean: float = 0.0
    std: PositiveFloat = 1.0


@SignalFactory.register("gaussian")  # Outermost: attrs replaces the class below it.
@define
class GaussianSignal(Signal[GaussianSignalConfig]):  # The type argument binds Config.
    """Signal of independent normal draws."""

    def sample(self, n: int, *, rng: np.random.Generator) -> NDArray[np.float64]:
        return rng.normal(self.config.mean, self.config.std, size=n)
```

`SignalFactory.from_config({"kind": "gaussian", "std": 2})` validates against `GaussianSignalConfig` and builds the
item; `make configs` writes `configs/signal/gaussian.yaml`, the file `signal=gaussian` selects. `MainConfig.signal`
resolves its kind through `SignalFactory.validate`, so a wrong kind (`signal.kind=gausian`, or `kind:` in a preset)
fails with exit code 2 and lists the registered kinds; `signal=gausian` fails earlier, in Hydra, which lists the files
in `configs/signal/`. The family's `__init__.py` imports `items`, so importing the family registers its kinds;
`make configs` and the invariant tests import the whole package, so they see every family even before any code uses
it.

## Extending

| to add | create | and |
|---|---|---|
| a family | `src/fimi_interprt_agent/<family>/base.py` + `items/` | place it in the import-linter `layers`; `make configs` |
| a signal | `src/fimi_interprt_agent/signals/items/<kind>.py` | `make configs`; select it with `signal=<kind>` |
| a decider | `src/fimi_interprt_agent/decisions/items/<kind>.py` | `make configs`; select it with `decider=<kind>` |
| an embedder | `src/fimi_interprt_agent/embedders/items/<kind>.py`; a Hugging Face model takes a commit sha as revision (RUN-3) | `make configs`; select it with `embedder=<kind>` |
| an item | `src/fimi_interprt_agent/<family>/items/<kind>.py` | `make configs` |
| an entry config | a schema in `config.py` listed in `GENERATED` as `defaults/<command>.yaml`, and `configs/<command>.yaml` composing it | a `cli/<command>.py` and a console script |
| a setting | a field with a default on the schema, described only if its name leaves something open (DOC-7) | `make configs` |

`make configs` writes files and never removes one: after renaming or removing a kind, delete its
`configs/<group>/<kind>.yaml`.

## Removing the example

Once the first real family exists, drop `signals` and `stats` from a clean working tree:

```bash
uvx copier update --defaults --data example=false
```

Copier deletes the example's files and takes its lines out of `config.py`, `cli/run.py`, `configs/run.yaml`, the
import layers and these docs. It marks conflicts inline, between `<<<<<<< before updating` and
`>>>>>>> after updating`: resolve them. The update also takes out the imports the example used: put back the ones
your own code still needs, which `make lint` lists as F821. Kinds, tests and presets you added under
`src/fimi_interprt_agent/signals/`, `tests/fimi_interprt_agent/signals/` or `configs/signal/` stay:
delete them, or move them into your own family. Then run `make configs` and `make check`.

## Tests

```bash
make test
make test-integration
```

`make test` runs the unit tests, in a few seconds; `make test-integration` runs the end-to-end ones, which carry the
`integration` marker. Fakes, not mocks (`unittest.mock` is banned by ruff). Each case covers a distinct behaviour;
child processes and servers only for what cannot be measured in process.

## Commits

Conventional Commits with the standard types (`feat fix docs refactor test build ci perf style chore revert`), an
optional scope, a lowercase imperative subject: one line, no articles, no body or trailers. Short-lived `<type>/<slug>`
branches, squash-merged. The commit-msg hooks check the type, the single line, its length, the lowercase start, the
final period and the articles. In an editor, write the subject on the first line: `conventional-pre-commit` refuses
one below git's comment lines and, where `core.commentChar` sets a comment character other than `#`, also one with no
blank line below it. PR descriptions follow `.github/pull_request_template.md`; `make github`, run once per repo with
the `gh` CLI, makes the squash commit the PR title alone.

## Deviations

None yet. A rule this repo can't follow yet goes here, with the reason. A rule that does not apply to it at all also
goes in `ignore` of the `[tool.conventions]` table in `pyproject.toml`, so the hooks skip it.

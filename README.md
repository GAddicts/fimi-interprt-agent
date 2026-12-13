# fimi-interprt-agent

Turns the clusters of a topikit run into narratives with a taxonomy place, a summary and quoted evidence.
It is for analysts and developers of the FIMI narrative pipeline who turn topikit's clusters into narratives.

How the code is built and how to change it: [CONTRIBUTING.md](CONTRIBUTING.md).

## Setup

```bash
make setup
cp .env.example .env
```

`make setup` installs the dependencies into `.venv` and the git hooks. After moving or renaming the folder, run
`rm -rf .venv && make setup`: the scripts in `.venv` name the old path.

`.claude/settings.json` turns on two Claude Code plugins, `conventions` and `nuikit`. Install them once per machine:

```text
/plugin marketplace add nuinashco/conventions
/plugin install conventions@nuinashco
/plugin install nuikit@nuinashco
```

The plugins follow the `main` branch of their repos and update themselves; only the Python packages are pinned
to release tags. A cloud session loads no plugins; there AGENTS.md sends Claude to the rules instead.

## Daily workflow

1. Import a stored run: `uv run fimi-interprt-agent-import-stored-run stored_run_dir=<db> run_name=stored_run`.
2. Sample each cluster's sets: `uv run fimi-interprt-agent-sample`, which reads that run's manifest.
3. Compare readers: `uv run fimi-interprt-agent-compare-readers stored_run_dir=<db> run_name=<name>`.
4. Every command takes overrides Hydra-style, such as `seed=1`, and writes `runs/<run_name>/`: the resolved
   `config.yaml` (secrets masked), `run.json` (git SHA, dirty flag, argv, start time) and the command's outputs.
5. Before committing: `make check`.

The example command, `uv run fimi-interprt-agent-run seed=1 run_name=baseline signal=constant`, writes `summary.json`.

A sweep needs a run name that differs for each job:
`uv run fimi-interprt-agent-run -m seed=1,2,3 'run_name=sweep_${hydra:job.num}'`.

## Commands

| command | does |
|---|---|
| `uv run fimi-interprt-agent-run` | validate the config, seed, start a run directory, sample the signal and write its summary |
| `uv run fimi-interprt-agent-compare-readers stored_run_dir=<db> run_name=<name>` | ask one decider (`decider=constant\|systemone\|haiku`; `text=translated` shows it the translation) whether sampled messages of a stored run state their cluster's narrative; writes `verdicts.parquet` and `agreement.json`, compared with each earlier run in `'against=[<name>]'` |
| `uv run fimi-interprt-agent-import-stored-run stored_run_dir=<db> run_name=stored_run` | write a stored run as a manifest with `messages.parquet`, `clusters.parquet` and `embeddings.npz`; `embedder=hashing` (default, free) or `embedder=sentence_transformers` (needs `uv sync --extra embeddings`; downloads the pinned model), `text=translated` embeds the translations |
| `uv run fimi-interprt-agent-sample manifest=<manifest.json>` | draw each cluster's reading, revise, confirm, near and far sets (`sampling.*` settings); writes `samples.parquet` and `sampling.json`. The default manifest is the one `run_name=stored_run` above writes |
| `uv run fimi-interprt-agent-configs` | regenerate `configs/` from the config schemas (`--check` only reports) |
| `make help` | list every make target |

## Configs

`configs/defaults/<command>.yaml` lists every setting of a command with its default, commented where the options or
meaning are not obvious. It is generated from the schemas in `src/fimi_interprt_agent/config.py`, so it is never
edited. Each command has its own entry config in `configs/`: `run.yaml`, `import_stored_run.yaml`, `sample.yaml` and
`compare_readers.yaml`.
`configs/signal/` holds one generated file per signal kind; `signal=<kind>` picks one.
To change a value:

| for | edit |
|---|---|
| one run | `key=value` on the command line; the run directory records it |
| a reusable variant of one part | a preset you add to its group, such as `configs/signal/noisy.yaml` below |
| every run of a command | its entry config in `configs/` (for `run`, `configs/run.yaml`), below its `defaults:` list |
| the default itself | the schema, then `make configs` |

A preset starts from a kind and changes some of its values. This one is selected with `signal=noisy`:

```yaml
# configs/signal/noisy.yaml
defaults:
  - gaussian

std: 3.0
```

Secrets go in `.env`, never on the command line, reach configs as `${oc.env:NAME,null}` and are typed
`SecretStr | None = None` in the schema: only those fields are masked in a run's `config.yaml` and in the command
line that `run.json` records.
The Claude key is `LLM_API_KEY` in `.env`: `decider=haiku` (`configs/decider/haiku.yaml`) composes the `anthropic`
decider and reads it into `api_key`, which a run's `config.yaml` masks.

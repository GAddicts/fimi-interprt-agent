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

1. Import a stored run, once per old run, with the script `scripts/import_stored_run.py` (see its docstring for the
   command): it embeds the messages and writes a manifest into a folder you name, such as `runs/stored_run`.
2. Sample each cluster's sets: `uv run fimi-interprt-agent-sample`, which reads that run's manifest.
3. Compare readers: `uv run fimi-interprt-agent-compare-readers stored_run_dir=<db> run_name=<name>`.
4. Name clusters: `uv run fimi-interprt-agent-name-clusters writer=haiku decider=systemone decider.model=<model>`.
   Place them in a taxonomy: `uv run fimi-interprt-agent-place-clusters decider@system_one=systemone
   system_one.model=<model> decider@system_two=haiku`.
5. Every command takes overrides Hydra-style, such as `seed=1`, and writes `runs/<run_name>/`: the resolved
   `config.yaml` (secrets masked), `run.json` (git SHA, dirty flag, argv, start time) and the command's outputs.
6. Before committing: `make check`.

A sweep needs a run name that differs for each job:
`uv run fimi-interprt-agent-run -m seed=1,2,3 'run_name=sweep_${hydra:job.num}'`.

## Commands

| command | does |
|---|---|
| `uv run fimi-interprt-agent-run` | validate the config, seed, start a run directory |
| `uv run fimi-interprt-agent-compare-readers stored_run_dir=<db> run_name=<name>` | ask one decider (`decider=constant\|systemone\|haiku`; `text=translated` shows it the translation) whether sampled messages of a stored run state their cluster's narrative; writes `verdicts.parquet` and `agreement.json`, compared with each earlier run in `'against=[<name>]'` |
| `uv run fimi-interprt-agent-sample manifest=<manifest.json>` | draw each cluster's reading, revise, confirm, near and far sets (`sampling.*` settings); writes `samples.parquet` and `sampling.json`. The default manifest is the one the import script writes into `runs/stored_run` |
| `uv run fimi-interprt-agent-name-clusters manifest=<manifest.json>` | write one sentence per cluster with a writer (`writer=scripted` default and free, `writer=haiku` pays), test, revise and confirm it with a reader (`decider=...`), and look for a second claim (`naming.*` settings; `limit_clusters=N` for a trial); a sentence outside `naming.min_words`..`naming.max_words` is asked for again up to `naming.length_retries` times, and one matching `prompts/attribution_phrases.txt` once; writes `narratives.parquet` (with `words`, `length_ok`, `attribution_flag` per cluster), `trace.jsonl` (message ids, never texts; `retry` marks a write asked again) and `summary.json`. The prompts are `prompts/*.md` |
| `uv run fimi-interprt-agent-place-clusters manifest=<manifest.json> taxonomy=<taxonomy.yaml>` | place each cluster in a taxonomy topic (and subtopic), or drop it as a noise category or `other`, or leave it `unsure`. System 1 (`decider@system_one=<kind>`, `concurrency` calls at once, 32 by default) answers the topic question for every member of every cluster, one text per duplicate family: the family's representative answers for all its members. A member is on a topic when its own largest answer is a topic, not `other`. The cluster's topic is the topic with the largest mean probability over its members, `other` left out, and stands when its lead (its mean minus the runner-up's, over the topics' summed means) reaches `placement.cutoff`. A cluster with fewer than `placement.min_on_topic_texts` families on a topic is dropped, and System 1 names its noise category from `placement.messages_per_cluster` messages of its reading set (a cluster too small for one: its first members). Below the cutoff, System 2 (`decider@system_two=<kind>`, such as `haiku`) reads up to `placement.messages_per_cluster` of the cluster's on-topic messages, the surest first, and chooses among System 1's three leading topics; when it fails, the cluster keeps System 1's topic as `unsure`. `placement.with_examples` adds each topic's examples to its answer. Both deciders default to `constant`, free; writes `placements.parquet` (no texts; with the lead, the on-topic count, the members read and the families), `message_topics.parquet` (one row per member: its family's representative, its topic, whether it is on a topic, the probabilities of its topic and of `other`, the answer's status) and `summary.json` (with the share decided by System 1 alone, the share of members on a topic, their counts per topic and System 1's decisions per second, also printed). The taxonomy file comes from `scripts/convert_old_taxonomy.py OLD_TOPICS_YAML data/taxonomies/ukraine_weekly.yaml`, which leaves out a topic named `Other` and splits each topic's text into its definition and its examples |
| `uv run fimi-interprt-agent-configs` | regenerate `configs/` from the config schemas (`--check` only reports) |
| `make help` | list every make target |

## Configs

`configs/defaults/<command>.yaml` lists every setting of a command with its default, commented where the options or
meaning are not obvious. It is generated from the schemas in `src/fimi_interprt_agent/config.py`, so it is never
edited. Each command has its own entry config in `configs/`: `run.yaml`, `sample.yaml`,
`compare_readers.yaml`, `name_clusters.yaml` and `place_clusters.yaml`.
To change a value:

| for | edit |
|---|---|
| one run | `key=value` on the command line; the run directory records it |
| a reusable variant of one part | a preset you add to its group, such as `configs/decider/<name>.yaml` |
| every run of a command | its entry config in `configs/` (for `run`, `configs/run.yaml`), below its `defaults:` list |
| the default itself | the schema, then `make configs` |

Secrets go in `.env`, never on the command line, reach configs as `${oc.env:NAME,null}` and are typed
`SecretStr | None = None` in the schema: only those fields are masked in a run's `config.yaml` and in the command
line that `run.json` records.
The Claude key is `LLM_API_KEY` in `.env`: `decider=haiku` (`configs/decider/haiku.yaml`) composes the `anthropic`
decider and reads it into `api_key`, which a run's `config.yaml` masks; `writer=haiku` (`configs/writer/haiku.yaml`)
does the same for the `anthropic` writer.

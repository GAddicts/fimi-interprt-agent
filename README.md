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
4. Place clusters in a taxonomy: `uv run fimi-interprt-agent-place-clusters decider@system_one=systemone
   system_one.model=<model>`. Name them from that placement:
   `uv run fimi-interprt-agent-name-clusters placements_dir=runs/<placement run> writer=haiku decider=systemone
   decider.model=<model>`. Match narratives written elsewhere against messages:
   `uv run fimi-interprt-agent-match-narratives narratives=<table> messages=<table> decider@system_one=systemone
   system_one.model=<model>`. Or run all of it, with quotes and summaries, in one folder:
   `uv run fimi-interprt-agent-interpret decider@system_one=systemone system_one.model=<model> writer=haiku`,
   adding `narratives_dir=runs/<naming run>` to quote and summarise an earlier naming run only, and
   `support.confirm=true decider@system_two=haiku` to have System 2 confirm its support first.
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
| `uv run fimi-interprt-agent-name-clusters manifest=<manifest.json>` | propose candidate narratives per cluster, assign every text to them and select a small set that covers the texts. With `placements_dir=<a place-clusters run folder>`, dropped clusters are skipped, only on-topic members are read and a topic's clusters form one scope; without it, each cluster is its own scope with all its members. A writer (`writer=scripted` default and free, `writer=haiku` pays) is shown up to `naming.sample_size` texts, each cut to `naming.excerpt_chars` at a paragraph or sentence end (round 1: half from the reading set, half at random; later rounds: families no candidate is supported by), and returns up to `naming.candidates_per_cluster` English sentences that interpret or report what a named actor said, and up to `naming.events_per_cluster` event reports; System 1 then gives each sentence its kind (`framing`, `statement` or `event`; `unknown` when the call fails); a sentence off `naming.min_words`..`naming.max_words` is asked for again up to `naming.length_retries` times, one matching `prompts/attribution_phrases.txt` once. System 1 (`decider=...`) answers `states`, `disputes` or `unrelated` for a text and a candidate, one text per duplicate family and every passage of `support.passage_chars` of a long text, `support.narratives_per_request` candidates per call; a text supports a candidate from `support.states_cutoff`. A candidate is first compared with the texts of its own cluster and of the `support.scope_neighbours` clusters of its scope with the most similar centroids (5; `null`: the whole scope). Up to `naming.rounds` rounds propose again for clusters with at least `naming.min_uncovered` unsupported families. A greedy cover then picks candidates (`support.*` settings), among the candidates of each kind apart, and later rounds count a text as covered only by a `framing` or `statement` candidate; each picked one is compared with the rest of the scope, and every candidate gets a status from the supports as they then stand, only picked ones selectable: `selected`, `review` (`low_support`, `too_broad`, `low_gain`), `redundant` (with the candidate covering it) or `unsupported`. With placements, the topic's texts in no cluster that are on it are then compared with its selected candidates; they count in their support but not in any cluster's coverage. A run whose first comparisons plus the expected later ones (`support.expected_pick_share` of the candidates picked) exceed `support.max_decisions` is refused before any call; the later comparisons then run within what is left, and picks left out are `complete=false` (see CONTRIBUTING, "Decisions guard"). Below `support.stage_b_sample_share` 1, each pick is first compared with that share of the rest of the scope and with the remainder only when `support.stage_b_min_sample_support` of the sample state it; one that stops there is `sampled=true`. With `support.confirm=true`, System 2 (`decider@system_two=<kind>`, such as `haiku`; built only then) reads again the support of the narratives of `support.confirm_statuses` and `support.confirm_kinds`, and a selected one it confirms too little of goes to `review` as `unconfirmed` (see CONTRIBUTING, "Confirmation"). A run where more than `max_failed_share` of a stage's decisions failed stops before writing results. Each scope is written to `scopes/<scope>/` as soon as it is named: its rows of the tables below, `result.json` and `scope.json`, what its result depends on; `naming.resume_dir=<the folder of an interrupted run>` copies each scope it finished with the same texts, settings, prompts and models instead of naming it again, and the decisions guard counts only the scopes left (see CONTRIBUTING, "Checkpoints"). Writes `narratives.parquet` (one row per candidate with its kind, its status and support counts, those in no cluster apart), `assignments.parquet` (one row per candidate and member message it was compared with, and whether the message is in a cluster), `clusters.parquet` (coverage per cluster, overall and by kind), `trace.jsonl` (writer calls by message id, never texts) and `summary.json` (coverage over families and member messages, candidates by status and by kind, coverage by kind, texts in no cluster read and covered, calls, tokens, decisions by stage and per second). The prompt is `prompts/propose.md` |
| `uv run fimi-interprt-agent-match-narratives narratives=<table> messages=<table>` | ask System 1 (`decider@system_one=<kind>`, `constant` by default and free) whether each message of a parquet table states each narrative of another (`narrative_id_column`, `sentence_column`, `message_id_column`, `text_column`; `limit_messages=N` for a trial; `pairs=<table>` asks only the listed narrative and message pairs, each message once about its listed narratives), every passage of a long text as in `name-clusters`; writes `assignments.parquet` and `summary.json` (supporting messages per narrative, decisions per second). With `support.confirm=true`, System 2 (`decider@system_two=<kind>`) reads again each pair System 1 says states, as in `name-clusters`, and both files gain its verdicts and figures |
| `uv run fimi-interprt-agent-place-clusters manifest=<manifest.json> taxonomy=<taxonomy.yaml>` | place each cluster in a taxonomy topic (and subtopic), or drop it as a noise category or `other`, or leave it `unsure`. System 1 (`decider@system_one=<kind>`, `concurrency` calls at once, 32 by default) answers the topic question for every member of every cluster and, unless `read_unclustered=false`, every message in no cluster (null cluster id in the manifest; equal texts form one family; never part of a placement), reading a text up to the end of its first passage of `placement.passage_chars`, one text per duplicate family: the family's representative answers for all its members. A member is on a topic when its own largest answer is a topic, not `other`. The cluster's topic is the topic with the largest mean probability over its members, `other` left out, and stands when its lead (its mean minus the runner-up's, over the topics' summed means) reaches `placement.cutoff`. A cluster with fewer than `placement.min_on_topic_texts` families on a topic is dropped, and System 1 names its noise category from `placement.messages_per_cluster` messages of its reading set (a cluster too small for one: its first members). Below the cutoff the cluster keeps System 1's topic as `unsure` (the count is printed); asking System 2 was measured to overturn more right topics than it fixed (on 91 clusters analysts reviewed it was asked about 23, corrected 1 and overturned 4, and System 1 alone agreed with them on 76 against 73), so with `placement.ask_system_two=true` only, System 2 (`decider@system_two=<kind>`, such as `haiku`; built and checked only then, so a run needs no key otherwise) reads up to `placement.messages_per_cluster` of the cluster's on-topic messages, the surest first, and chooses among System 1's three leading topics, and a subtopic System 1 is unsure of; when it fails, the cluster keeps System 1's topic as `unsure`. `placement.with_examples` (off: examples changed no result and made the question 2.5 times slower) adds each topic's examples to its answer. Both deciders default to `constant`, free; writes `placements.parquet` (no texts; with the lead, the on-topic count, the members read and the families), `message_topics.parquet` (one row per member, then per message in no cluster with a null cluster id: its family's representative, its topic, whether it is on a topic, the probabilities of its topic and of `other`, the answer's status) and `summary.json` (with the share decided by System 1 alone, the share of members on a topic, their counts per topic and System 1's decisions per second, also printed). The taxonomy file comes from `scripts/convert_old_taxonomy.py OLD_TOPICS_YAML data/taxonomies/ukraine_weekly.yaml`, which leaves out a topic named `Other` and splits each topic's text into its definition and its examples |
| `uv run fimi-interprt-agent-interpret manifest=<manifest.json> taxonomy=<taxonomy.yaml>` | place (as `place-clusters`), name (as `name-clusters`, from that placement), then quote and summarise, all in one run folder; System 1 is `decider@system_one=<kind>` for every step, the writer `writer=<kind>`. `placements_dir=<a place-clusters or interpret run folder>` copies its placements instead of placing; `narratives_dir=<a name-clusters or interpret run folder>` copies its narratives and assignments (and its placements, unless `placements_dir` is set) and runs only the last two steps, after confirmation when `support.confirm=true` (as in `name-clusters`): this confirms a finished run. Each step writes its tables before the next starts, so a run that dies goes on from the last step done: `placements_dir=<that run>` after placement, adding `naming.resume_dir=<that run>` to keep the scopes it named, `narratives_dir=<that run>` after naming. When a narrative's support was confirmed, evidence quotes only the texts System 2 confirmed, and so the summary rests on them. Evidence: for each `selected` or `review` narrative, up to `evidence.texts_per_narrative` supporting texts, one per duplicate family, the highest probability of `states` first and distinct sources first; the passage that stated the narrative is split into sentences (at `.`, `!`, `?`, the ellipsis and their counterparts in other scripts followed by a space or the end, after full-width marks, and at line breaks), sentences longer than `evidence.max_quote_chars` are left out. With `evidence.method=pick` (default), one System 1 call per text, whose state is the narrative, asks which of its sentences states the claim (in consecutive groups of at most `evidence.sentences_per_question`; a group of one needs no call), and the `states` question is then asked about each pick read alone; with `evidence.method=every`, it is asked about every sentence read alone. The `evidence.quotes_per_narrative` best sentences at or above `evidence.sentence_cutoff` are its quotes, one per text, distinct sources first; the evidence status is `single_text` (one family; with its number of sources), `ok` (at least `evidence.min_quotes` quotes) or `thin`. Summary: for each `selected` narrative with a quote, the writer gets the sentence and the best quotes of up to `summary.quotes_shown` texts in their language, with no source, date or count, and writes two to four English sentences of at most `summary.max_words` words that state only what is claimed; a summary over the limit, matching `prompts/attribution_phrases.txt`, holding a number in neither the narrative nor the quotes, or holding a word of `summary.source_words` (talk about who says the claim) is asked for again with the reason up to `summary.retries` times, and the last one is kept with the checks it fails. Writes `placements.parquet`, `message_topics.parquet`, `narratives.parquet` (the naming columns plus `evidence_status`, `quotes`, `single_text_sources`, `summary`, `summary_status`, `summary_checks_failed`, `summary_calls`), `assignments.parquet`, `evidence.parquet` (one row per kept sentence: narrative, message, rank, whether it is a reported quote, the quote, its offsets in the message's text, probability, source and time), `clusters.parquet`, `trace.jsonl` (writer calls by message id) and `summary.json` (each step's figures and wall time). The prompt is `prompts/summarise.md` |
| `uv run fimi-interprt-agent-configs` | regenerate `configs/` from the config schemas (`--check` only reports) |
| `make help` | list every make target |

## Configs

`configs/defaults/<command>.yaml` lists every setting of a command with its default, commented where the options or
meaning are not obvious. It is generated from the schemas in `src/fimi_interprt_agent/config.py`, so it is never
edited. Each command has its own entry config in `configs/`: `run.yaml`, `sample.yaml`,
`compare_readers.yaml`, `name_clusters.yaml`, `place_clusters.yaml`, `match_narratives.yaml` and `interpret.yaml`.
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

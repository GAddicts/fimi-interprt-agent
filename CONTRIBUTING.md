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
        paths["paths.py<br/>repository paths, environment reads"]:::side
        storedruns["evaluation/stored_runs/<br/>loads a stored run's parquet tables"]:::side
        manifests["pipeline/inputs/manifests/<br/>schema.py: manifest format; loading.py: reads, writes, fingerprints"]:::side
        index["pipeline/inputs/index/<br/>search.py: nearest messages; loading.py: builds from a manifest"]:::side
        decisions["pipeline/models/decisions/<br/>family: deciders that answer closed questions"]:::side
        questions["evaluation/comparison/questions.py, verdicts.py, agreement.py<br/>items, verdicts, agreement"]:::pure
        creport["evaluation/comparison/report.py<br/>asks the decider, writes verdicts and agreement"]:::side
        selection["evaluation/stored_runs/selection.py<br/>chooses the messages to export"]:::pure
        exporting["evaluation/stored_runs/exporting.py<br/>writes a stored run as a manifest"]:::side
        sets["pipeline/steps/sampling/families.py, sets.py, figures.py<br/>duplicate families, sample sets, figures"]:::pure
        sreport["pipeline/steps/sampling/report.py<br/>reads texts, writes samples and figures"]:::side
        writers["pipeline/models/writers/<br/>family: models that write text to a schema"]:::side
        embedders["pipeline/models/embedders/<br/>family: models that embed sentences"]:::side
        asking["pipeline/models/decisions/asking.py, questions.py<br/>asks many questions, the standard question"]:::side
        nsteps["pipeline/steps/naming/steps.py<br/>scopes, shown texts, requests, summary"]:::pure
        nloop["pipeline/steps/naming/loop.py<br/>proposes per cluster, assigns, selects for one scope"]:::side
        nreport["pipeline/steps/naming/report.py<br/>reads prompt, phrases and placements; writes the tables and scope checkpoints"]:::side
        nstage["pipeline/steps/naming/stage.py<br/>the naming stage the commands share: scopes, estimate, names or resumes, writes, confirms"]:::side
        nchunks["pipeline/steps/naming/chunks.py<br/>chunk clusters named, chunks shown, merge rounds"]:::pure
        nchunkloop["pipeline/steps/naming/chunk_loop.py<br/>writer proposes, System 1 judges pairs and reads chunks"]:::side
        nchunkreport["pipeline/steps/naming/chunk_report.py<br/>reads message topics, writes the chunk tables"]:::side
        nchunkstage["pipeline/steps/naming/chunk_stage.py<br/>chunk naming in interpret: name, merge, count, confirm, write"]:::side
        scounting["pipeline/steps/support/counting.py<br/>shortlist by similarity, tail sample, estimates"]:::pure
        passages["pipeline/steps/sampling/passages.py<br/>splits a text into passages"]:::pure
        ssteps["pipeline/steps/support/steps.py<br/>verdicts, greedy cover, statuses, figures"]:::pure
        sloop["pipeline/steps/support/loop.py<br/>asks System 1 about every passage and candidate"]:::side
        sreport2["pipeline/steps/support/report.py<br/>reads narratives and messages, writes assignments"]:::side
        taxonomies["pipeline/inputs/taxonomies/<br/>schema.py: taxonomy format; loading.py: reads it"]:::side
        psteps["pipeline/steps/placement/steps.py<br/>questions, member topics, drop and outcome rules"]:::pure
        ploop["pipeline/steps/placement/loop.py<br/>reads every family with System 1, places clusters, asks System 2 only if set"]:::side
        preport["pipeline/steps/placement/report.py<br/>writes placements, member topics and summary"]:::side
        pstage["pipeline/steps/placement/stage.py<br/>the placement stage the commands share: samples, places, writes"]:::side
        esteps["pipeline/steps/evidence/steps.py<br/>sentences, texts and quotes picked, status"]:::pure
        eloop["pipeline/steps/evidence/loop.py<br/>System 1 picks a sentence per group of a text, then reads it alone"]:::side
        ereport["pipeline/steps/evidence/report.py<br/>reads narratives and support, confirmed only when asked, writes evidence"]:::side
        msteps["pipeline/steps/summary/steps.py<br/>request, checks of a summary"]:::pure
        mloop["pipeline/steps/summary/loop.py<br/>asks the writer, again while a check fails"]:::side
        mreport["pipeline/steps/summary/report.py<br/>reads the prompt, writes narratives, trace, figures"]:::side
        stores["pipeline/models/stores/<br/>family: databases of messages, links and vectors"]:::side
        tsteps["pipeline/steps/tracing/steps.py<br/>URL forms, link and semantic rows, figures"]:::pure
        tloop["pipeline/steps/tracing/loop.py<br/>asks the store for linking and nearest posts"]:::side
        treport["pipeline/steps/tracing/report.py<br/>reads narratives and support, writes post traces"]:::side
        cli --> config
        cli --> paths
        config --> decisions
        cli --> storedruns
        cli --> questions --> decisions
        questions --> storedruns
        index --> manifests
        cli --> creport --> questions
        creport --> decisions
        cli --> selection
        cli --> exporting --> manifests
        exporting --> selection
        config --> sets --> index
        cli --> sets
        cli --> index
        cli --> manifests
        cli --> sreport --> sets
        sreport --> manifests
        config --> writers
        config --> nsteps
        cli --> writers
        cli --> nloop --> nsteps --> writers
        nloop --> sloop --> ssteps --> passages
        sloop --> asking
        nsteps --> ssteps
        nsteps --> passages
        cli --> nreport --> nsteps
        cli --> nstage --> nloop
        nstage --> nreport
        nstage --> sloop
        nstage --> sreport2
        nreport --> sreport2 --> ssteps
        cli --> sloop
        cli --> sreport2
        config --> ssteps
        creport --> asking
        config --> psteps
        cli --> taxonomies
        cli --> ploop --> psteps --> taxonomies
        psteps --> decisions
        psteps --> sets
        ploop --> asking
        ploop --> passages
        cli --> preport --> psteps
        cli --> pstage --> ploop
        pstage --> preport
        config --> esteps
        cli --> eloop --> esteps --> ssteps
        eloop --> asking
        cli --> ereport --> esteps
        config --> msteps
        cli --> mloop --> msteps --> esteps
        msteps --> nsteps
        mloop --> writers
        cli --> mreport --> msteps
        config --> embedders
        cli --> embedders
        cli --> nchunkstage --> nchunkloop --> nchunks --> nsteps
        nchunkstage --> nchunkreport --> nchunks
        nchunkstage --> embedders
        nchunkstage --> scounting --> ssteps
        nchunks --> scounting
        nchunkloop --> sloop
        nchunkreport --> sreport2
        cli --> nchunkreport
        config --> stores
        config --> tsteps
        cli --> stores
        cli --> tloop --> tsteps --> stores
        tloop --> stores
        tsteps --> ssteps
        cli --> treport --> tsteps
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
`evaluation/comparison` shows the split: `questions.py`, `verdicts.py` and `agreement.py` decide, `report.py` calls the decider
and writes. A `decisions` kind is
effectful (it calls a model), but its request building and reply parsing are pure module functions that the unit
tests cover. `sampling` splits the same way: `families.py`, `sets.py` and `figures.py` decide from an index and a
generator, and `report.py` reads the texts and writes the results. Each cluster draws with its own generator, made
from the seed and a hash of the cluster's id, so clusters drawn in any order get the same sets. `passages.py` splits a long text into
passages at blank lines, then at sentence ends, keeping their offsets. `support` splits the same way: `steps.py`
turns the answers about a text's passages into its verdict (its passage most likely to state the narrative), refuses a
run whose estimate of decisions is too large, runs the greedy cover among the candidates of each kind apart and gives every candidate its status and figures;
`loop.py` asks System 1 about every passage of every family representative, several candidates per call, and
`report.py` reads the tables `match-narratives` takes and writes the assignments. `loop.confirm` has System 2 read again each pair System 1 says states, on its stored passage, and `steps.py` turns its answers into confirmed support and the `unconfirmed` rule; `naming/stage.py`'s `confirm` runs that on a naming run's tables, fresh or stored. `naming` proposes and owns the loop:
`steps.py` forms the scopes (a placed topic's clusters, or each cluster alone), chooses the texts a proposal shows and
builds the writer's requests and the run's figures, and `loop.py`, for one scope, asks the writer for candidates per
cluster and round, asking again when a sentence is off length or attributes the claim and recording each call by
message id, never by text, has System 1 give each new candidate its kind (framing, statement or event), has `support` compare each new candidate with the texts of its cluster's neighbourhood (the clusters of the scope with the nearest centroids), lets `support` select, compares each picked candidate with the rest of the scope, each passage asked about every pick that lacks its text in one call (`steps.py`'s `text_groups`), and the selected ones with the scope's texts in no cluster;
`report.py` reads the prompt, the phrase list and a placement run and writes the results. A `writers` kind is effectful like a `decisions` kind, with its request building and reply
parsing in pure module functions. `placement` splits the same way: `steps.py` builds the topic, noise and subtopic
questions from a taxonomy and System 2's cluster-level topic question, gives each member its family
representative's topic answer, chooses the cluster's topic from all its members (largest mean among the topics, its
lead over the runner-up), counts its on-topic families and holds the drop and outcome rules; `loop.py` asks System 1
about every family representative of every cluster, and of the messages in no cluster, in one pool of calls and, only with `placement.ask_system_two`, System 2 once per
cluster below the cutoff, with its on-topic messages (else that cluster is `unsure`), and `report.py` writes
the placements and one row per member and per message in no cluster. The `cascade`
decider kind asks a first decider and passes the question to a second below its cutoff; `Decision.decided_by` records
the kind that answered. `evidence` splits the same way: `steps.py` splits a passage into
sentences with their offsets, builds the question which sentence states a claim, picks a narrative's supporting texts (one per duplicate family, the surest first,
distinct sources first) and its quotes (the best sentence of each text from a cutoff, distinct sources first) and
gives it its status; `loop.py` has System 1 pick the likeliest sentence of each text (`method=pick`) or take every
sentence (`method=every`), then asks about each candidate read alone, one call for every narrative that may quote it;
and `report.py` reads a naming run's narratives and assignments, keeping only the families System 2 confirmed of a narrative it was asked about, and writes the quotes. `summary` sits above `naming`,
whose word count, phrase list and prompt versions it reuses: `steps.py` builds the writer's request from the
narrative and its quotes alone and checks a summary's length, attribution, numbers and words that talk about sources; `loop.py` asks again with the reasons; `report.py`
adds the evidence and summary columns to the narratives. `stage.py` in `placement` and in `naming` runs
each stage as `place-clusters`, `name-clusters` and `interpret` all call it. `Decider.decide_all` asks several questions about one text; the `systemone` kind sends them
in one call, which the decision model answers about seven times faster than one call per question. With
`first_question_alone` it asks the first question alone and the rest once that is answered, so a server that caches
prompt prefixes and puts the text before the questions can reuse the text it read, which is unverified; a failure of either call fails the whole batch.

`tracing` sits above `support`, whose question and loop it reuses: `steps.py` normalises a link (no scheme, user,
leading `www.`, `m.` or `amp.`, fragment, trailing slash or tracking parameter, the other parameters sorted), turns
the store's linking posts into one row per narrative, post and article they link to, keeps each near post once by its
nearest chunk, and sums up the figures; `loop.py` asks the store; `report.py` reads a run's narratives by status and
the messages that state each (only those System 2 confirmed of a narrative it was asked about) and writes
`post_traces.parquet`. A `stores` kind is effectful, its SQL building and row mapping pure module functions. The
store matches links by `stores/base.py`'s `link_key`, which the `pgvector` kind writes in SQL with the same patterns:
a coarser key than `normalise_url`'s form (the query goes, the path is lowercase), so the store returns every link
that may match and `steps.py` keeps those that do. The `pgvector` kind never prepares a statement, so Postgres plans
each k-NN query with its values and uses the model's partial HNSW index, and keeps its filters inside the subquery
that orders by distance.

The agent never embeds a message or a chunk: the clustering tool supplies those embeddings. An old stored run has
none, so `scripts/import_stored_run.py` embeds it once, with its own dependencies, and writes it with
`evaluation.stored_runs`. Chunk naming embeds only the candidates' sentences, with an `embedders` kind: one that asks a
served model over HTTP keeps torch out of the agent, and the command refuses an embedder whose model or revision is not
the one the chunk embeddings name, or whose vectors have another dimension. `trace-posts` embeds each narrative's
sentence the same way and refuses an embedder whose model is not the one `vec.models` names for `store.model_id`, or
whose vectors have another dimension than the store's.

`nuikit` is the library every project from the template builds on: what schemas and families extend, and what an
entry point sets up before it runs. `[tool.uv.sources]` pins its release tag; `copier update` moves the pin when the
template moves to a new release, and fixes go to [nuinashco/nuikit](https://github.com/nuinashco/nuikit). Install
with uv: pip does not read `[tool.uv.sources]` and would look for nuikit and conventions-hooks on PyPI, where they
are not published.

## Decisions guard

`naming/stage.py` refuses a run before any call when stage A (every candidate a cluster may propose against its
neighbourhood) plus the expected stage B and texts in no cluster exceed `support.max_decisions`; the expected figures
take `support.expected_pick_share` of the candidates as picked, and the message also gives the upper bounds. Each scope
then gets what is left of `support.max_decisions` after the scopes named before it in this run, less stage A and the
expected figures of the scopes after it; scopes resumed from a checkpoint count nowhere; within it `naming/loop.py` completes the picks, most stage A support first, while they fit, and
then compares the selected ones with the texts in no cluster the same way. A pick left out keeps its stage A support,
`narratives.parquet` marks it `complete=false`, and `summary.json` counts the selected ones as `incomplete`.

Below `support.stage_b_sample_share` 1, stage B runs in two passes: every pick is first compared with a sample of its
texts outside its neighbourhood (`naming/steps.py`'s `split_sample`, drawn with its cluster's generator; at least 100
texts, so a pick with at most 100 such texts takes them all), all samples in one pass, then the picks whose sample holds at least
`support.stage_b_min_sample_support` supporting families (`find_going_on`) with the rest in a second. Each pass runs within
the budget as above, so the two together never exceed it. A pick that stops after its sample keeps the support found
so far, uncounted beyond it: `narratives.parquet` marks it `sampled=true`, `summary.json` counts the selected ones as
`sampled`, and `stage_b_sampled` logs each scope's picks, those sampled only and the pairs of each pass. The guard's
figures still count every stage B text.

## Checkpoints

`naming/stage.py` writes each scope to `<run_dir>/scopes/<scope>/` as soon as it is named: its rows of
`narratives.parquet`, `assignments.parquet`, `clusters.parquet` and `trace.jsonl`, its whole `ScopeResult` in
`result.json` and, last, `scope.json`, its fingerprint (`naming/steps.py`'s `fingerprint`: the scope, its clusters
with their member and family counts, a hash of its texts, the naming and support settings, the prompt versions, the
writer's and decider's kind and model, the seed). The folder is written as `.<scope>.part` and renamed when complete,
so a killed run leaves none that looks finished; a scope id that is not a plain file name gets a hash appended. With
`naming.resume_dir`, `prepare` reads the fingerprints stored there, and `plan_resume` keeps each scope whose stored
fingerprint equals the current one: `name` copies its folder and reads its result instead of naming it
(`scope_resumed`); one that differs is named again (`scope_checkpoint_stale`, with the keys that differ), and one
without `scope.json` too. `support.max_decisions`, `support.expected_pick_share`, the confirmation settings and
`naming.resume_dir` stay out of the fingerprint: they change what a run may spend, never what a scope finds. The two
sample-first settings stay out of it while `support.stage_b_sample_share` is 1, so checkpoints written before they
existed still match. The final
tables are written from every scope's result in scope order, so a resumed run writes the tables an uninterrupted one
does, but for the times of the calls and whatever a binding `support.max_decisions` changes.

## Confirmation

With `support.confirm=true`, `naming/stage.py`'s `confirm` reads a naming run's tables, fresh or copied by
`narratives_dir`, and has System 2 answer the `states` question once per supporting family of each narrative whose
status is in `support.confirm_statuses` and kind in `support.confirm_kinds`, on the passage System 1's verdict stands on,
`support.confirm_concurrency` calls at once; the `anthropic` decider retries rate limits and transient errors with
growing pauses (`max_retries`). More pairs than `support.max_confirm_calls` stop the run before any System 2 call, the
earlier tables already written. A refused or failed call leaves its pair unknown and is counted. A selected narrative
with fewer than `support.min_support_texts` confirmed families, or a confirmed share (of the families System 2
answered about) below `support.min_confirmed_share`, goes to `review` as `unconfirmed`. The tables gain:
`assignments.parquet` `system_two_verdict`, `confirmed` and `confirm_status`; `narratives.parquet`
`families_confirmed`, `messages_confirmed` and `confirmed_share`; `clusters.parquet` `families_covered_confirmed` and
`covered_share_confirmed` (only confirmed support of selected narratives counts); `summary.json` a `confirm` part with
the pairs, the confirmed share overall and per kind, the narratives moved to review, the coverage on confirmed support,
tokens and wall time. Evidence then quotes only confirmed texts of a narrative that was asked about.
`match-narratives` with `support.confirm=true` asks System 2 about every pair System 1 says states.

## Chunk naming

`interpret` chooses how it names once, in `main`: `_choose_naming` returns one of three `_Naming` implementations,
copied from `narratives_dir`, by message (the naming stage) or, with `chunk_naming.enabled`, by chunk. Each says
whether it needs System 2, checks itself before the run starts, names, confirms and says what to print; chunk naming
reads its chunks, their texts and the titles when it is chosen, before any call, and confirms its own counts.

`naming/chunk_stage.py` runs after placement and hands evidence and summary the same two tables a naming run writes.
Its settings are `chunk_naming` (`naming/chunks.py`'s `ChunkNamingConfig`, which extends `support/counting.py`'s
`CountConfig`), apart from `naming` and `support`, so a message run and its checkpoints never see them; the writer's
request and what it shows follow `naming`, the guards and the status rule `support`. `naming/chunks.py` decides: which
chunk clusters are named (`describe`), which chunks the writer sees (`order_by_centrality`, `pick_shown`,
`format_shown`), the candidates of a reply (`parse_candidates`, built on `steps.split_claims`), the merge, and the
narratives with their supporting parents (`assemble`, with `read_chunks`, `best_chunks` and `locate`). `merge` runs
rounds over the groups' representatives: `shortlist_pairs` shortlists each one's nearest of its own list, the pairs
not judged in an earlier round are judged (the same from `merge_sure`, else by the `judge` it is given), an earlier
answer stands, and `group_by_leader` has each representative join the leader with the most parents it was judged the
same as. The other members of a joining group are each judged against the leader they join; those judged different
stay, under the one with the most parents, and are judged against it in turn, so every member was judged the same as
its own representative. `chunk_loop.py`'s `PairJudge` is that judge: System 1's `states` question asked both ways,
the pair the same when both reach `merge_threshold`. `support/counting.py` decides the count: `topic_pools` and
`pool_of` give a narrative's pool (the chunks of its topics), `shortlist` ranks it by similarity, keeps the first
`exact_depth` of it and the own clusters' chunks, and reads the first `exact_step` ranks and those chunks;
`continues` says whether the share System 1 says states in the last `tail_window` ranks read lets it go on, and
`advance` reads the next step. `chunk_stage.py`'s `_read_steps` runs each step as one batch over every narrative still
going, so the calls stay at full concurrency, and the guard counts every narrative read to `exact_depth`.
`samples_tail` passes only a narrative read to `exact_depth` whose window still passes; `draw_tail` samples beyond
with the narrative's generator (`sets.cluster_rng` of the seed and its id). `draw_confirmations` picks the yes
families System 2 reads, at most `confirm_sample` split between the exact set and the tail, with a generator of the
seed and `<id>/confirm`, and `count_totals` scales System 1's yes counts by the shares System 2 confirmed, with
`wilson`, counting outright what it read in full; `judge_count` gives the status. `chunks.locate` places a chunk in
its message by pieces of 40 characters when the chunker cleaned the text it cut, so it is no verbatim slice. A shortlist drops its tail's rows once
read (`slim`), so a large pool is held for one narrative at a time; a sampled one is ranked again. Chunks with equal
texts are one family, read and confirmed once.

## Import layers

Dependencies point down: `cli` > `config` > `evaluation` > `pipeline` > `paths`. `evaluation` may import `pipeline`;
`pipeline` never imports `evaluation` or `cli`. Inside `pipeline`, `steps` > `models | inputs`; inside each group:

- `steps`: `summary` > `naming | placement | evidence | tracing` > `support` > `sampling`;
- `models`: `decisions | writers | embedders | stores | http_logs`;
- `inputs`: `index` > `manifests | taxonomies`;
- `evaluation`: `comparison` > `stored_runs`.

Siblings joined by `|` never import each other, and any layer may import `nuikit`.
The import-linter contracts in `pyproject.toml`, one per container, enforce the order. Each is exhaustive, so a new
subpackage fails `make check` until it is placed in `layers`: a domain goes into the group it belongs to, as a
sibling of the domains it doesn't import or in a layer above them. A standalone subpackage (a proxy, a client) also
gets a `forbidden` contract that keeps it from importing the rest of the package except `paths` (ARC-1).

## Main run

```mermaid
sequenceDiagram
    participant run as cli/run.py
    participant nuikit
    run->>nuikit: MainConfig.from_hydra(cfg) validates the composed config
    run->>nuikit: configure_logging, then seed_everything returns rng
    run->>nuikit: start_run writes config.yaml and run.json into runs/run_name/
```

## Repository layout

```text
configs/                  Hydra YAML; generated files say so in their first line
  run.yaml                entry config of fimi-interprt-agent-run: picks groups, holds this repo's choices
  compare_readers.yaml    entry config of fimi-interprt-agent-compare-readers
  name_clusters.yaml      entry config of fimi-interprt-agent-name-clusters
  place_clusters.yaml     entry config of fimi-interprt-agent-place-clusters; picks two deciders, decider@system_one and decider@system_two (built only with placement.ask_system_two)
  match_narratives.yaml   entry config of fimi-interprt-agent-match-narratives; picks System 1 as decider@system_one
  interpret.yaml          entry config of fimi-interprt-agent-interpret; picks decider@system_one, decider@system_two, the writer and the embedder
  trace_posts.yaml        entry config of fimi-interprt-agent-trace-posts; picks decider@system_one, the embedder and the store
  defaults/<command>.yaml every setting of a command's schema with its default (generated)
  decider/<kind>.yaml     each decider kind with its defaults, selected by decider=<kind> (generated)
  writer/<kind>.yaml      each writer kind with its defaults, selected by writer=<kind> (generated); haiku.yaml is a preset
  embedder/<kind>.yaml    each embedder kind with its defaults, selected by embedder=<kind> (generated)
  store/<kind>.yaml       each store kind with its defaults, selected by store=<kind> (generated)
  sample.yaml             entry config of fimi-interprt-agent-sample
  hydra/default.yaml      a run gets no Hydra files; the app writes runs/
src/fimi_interprt_agent/
  cli/                    one module per console script: the composition roots
  config.py               entry config schemas + GENERATED (files `make configs` writes)
  pipeline/               the stages of the agent, in three groups
    inputs/               what the stages read
      manifests/          manifest of a clustering run, its chunks optional: schema.py is the format, loading.py reads, writes and fingerprints it
      taxonomies/         an analyst's taxonomy: schema.py is the format (topics, subtopics, noise), loading.py reads it
      index/              nearest-message search: search.py is pure numpy, loading.py builds the message or chunk index from a manifest
    models/               what the stages call
      decisions/          family: deciders that answer a closed question about a text (constant, systemone, anthropic, cascade); asking.py asks many at once, questions.py holds the standard questions
      writers/            family: models that write text to a JSON schema (scripted, anthropic)
      embedders/          family: models that embed sentences (hashed, openai_compatible)
      stores/             family: databases of messages, the links they carry and their vectors (pgvector)
      http_logs.py        quiets the HTTP clients' request lines below debug, for every command
    steps/                the domain logic of the commands
      sampling/           a cluster's sets: families.py groups duplicates, sets.py draws, figures.py sums up, passages.py splits long texts, report.py writes
      support/            assign texts to narratives and select a cover: steps.py decides, counting.py counts chunks, loop.py asks System 1, report.py reads and writes tables
      naming/             name clusters: steps.py forms scopes and requests, loop.py proposes, assigns and selects for one scope, report.py writes, stage.py runs the stage for every command; chunks.py, chunk_loop.py, chunk_report.py and chunk_stage.py name chunk clusters
      placement/          place clusters: steps.py builds questions and decides, loop.py places one cluster, report.py writes, stage.py runs the stage for every command
      evidence/           quote narratives: steps.py splits sentences and picks, loop.py asks System 1, report.py reads and writes tables
      summary/            summarise narratives: steps.py counts figures and checks, loop.py asks the writer, report.py writes
      tracing/            trace narratives to posts by link and k-NN: steps.py decides, loop.py asks the store, report.py reads and writes tables
  evaluation/             offline checks of the pipeline
    stored_runs/          stored run of the old pipeline: model.py holds the records, loading.py reads the parquet tables, selection.py chooses the messages to export, exporting.py writes them as a manifest
    comparison/           compare readers: questions.py builds items, agreement.py compares, report.py asks and writes
  paths.py                repository paths, from the .project-root marker; environment_value reads a variable (ENV-3)
tests/                    mirrors src/ module by module
  test_invariants.py      configs compose and are fresh, kinds build, import layers hold
  integration/            end to end, `-m integration`
scripts/                  exploratory or one-time runnables, never imported; rerun ones become cli/ commands; import_stored_run.py embeds an old stored run once; hnsw_bench.py measures the k-NN query against an exact scan, cluster_bench.py times CPU against GPU clustering
deploy/                   how things run on a machine, not Python: serve_decision_model.sh and serve_embedding_model.sh start the vLLM servers in Docker
notebooks/                exploration only, outputs stripped; reference/ for third-party notebooks
.claude/                  settings.json enables the plugins; rules/ holds the template's rules
prompts/                  product content, not Python
  propose.md              system prompt of the proposing step
  summarise.md            system prompt of the summary step
  attribution_phrases.txt wordings a narrative or summary must not hold (spec F30): substrings, `re:` regular expressions
docs/                     product spec and its HTML page
runs/ data/               gitignored
```

## Families

A family is a concept with several implementations chosen by a config `kind`. The `nuikit` plugin's `add-family` and
`add-family-item` skills walk through adding one.

```text
src/fimi_interprt_agent/pipeline/models/<family>/
  base.py        <Family> (attrs ABC), <Family>Config, <Family>Factory (config_group = "<family>")
  items/
    __init__.py  import_submodules(__name__)
    <kind>.py    @<Family>Factory.register("<kind>") above @define
```

```python
class SquareConfig(ShapeConfig):
    """Square settings."""

    side_m: float = Field(default=1.0, gt=0)


@ShapeFactory.register("square")  # Outermost: attrs replaces the class.
@define
class Square(Shape[SquareConfig]):  # The type argument binds Square.Config.
    """Axis-aligned square."""

    def area(self) -> float:
        return self.config.side_m**2
```

`ShapeFactory.from_config({"kind": "square", "side_m": 2})` validates against `SquareConfig` and builds the item;
`make configs` writes `configs/shape/square.yaml`, the file `shape=square` selects. The family's `__init__.py` imports
`items`, so importing the family registers its kinds; `make configs` and the invariant tests import the whole package,
so they see every family even before any code uses it.

## Extending

| to add | create | and |
|---|---|---|
| a family | `src/fimi_interprt_agent/pipeline/models/<family>/base.py` + `items/` | place it in the `layers` of the `pipeline.models` contract; `make configs` |
| a decider | `src/fimi_interprt_agent/pipeline/models/decisions/items/<kind>.py` | `make configs`; select it with `decider=<kind>` |
| a writer | `src/fimi_interprt_agent/pipeline/models/writers/items/<kind>.py` | `make configs`; select it with `writer=<kind>` |
| an embedder | `src/fimi_interprt_agent/pipeline/models/embedders/items/<kind>.py` | `make configs`; select it with `embedder=<kind>` |
| a store | `src/fimi_interprt_agent/pipeline/models/stores/items/<kind>.py` | `make configs`; select it with `store=<kind>` |
| an item | `src/fimi_interprt_agent/pipeline/models/<family>/items/<kind>.py` | `make configs` |
| an entry config | a schema in `config.py` listed in `GENERATED` as `defaults/<command>.yaml`, and `configs/<command>.yaml` composing it | a `cli/<command>.py` and a console script |
| a setting | a field with a default on the schema, described only if its name leaves something open (DOC-7) | `make configs` |

`make configs` writes files and never removes one: after renaming or removing a kind, delete its
`configs/<group>/<kind>.yaml`.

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

- LAY-7: `scripts/convert_old_taxonomy.py` writes the taxonomy `place_clusters.yaml` reads by default into the
  gitignored `data/taxonomies/`, not a committed and pinned file: the taxonomy is the analysts' and its source file
  lies outside this repository, so a new checkout runs the script once.

- LAY-4/LAY-7: `deploy/` holds the scripts that run servers on the GPU machine (vLLM decision and embedding
  models), apart from the exploratory `scripts/`, because they are rerun on every machine setup and the README points
  to them.

A rule this repo can't follow yet goes here, with the reason. A rule that does not apply to it at all also
goes in `ignore` of the `[tool.conventions]` table in `pyproject.toml`, so the hooks skip it.

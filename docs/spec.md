# Spec: FIMI interpretation agent

Status: draft for review, 13 Dec 2026, fourth revision. It follows an independent design review
(`docs/spec-review.md`; section 12 lists what it changed) and the owner's review of 13 Dec (section 13). Phase 1 of 4
(specify, plan, tasks, implement). Nothing here is built. A visual version of this spec is `docs/spec.html`.

Requirement ids are stable across revisions: changed requirements keep their number, new ones are added at the end
(F29 to F32).

## 1. Objective

The agent turns a finished [topikit](https://github.com/nuinashco/topikit) clustering run into narratives an analyst
can use. For every cluster it writes a narrative sentence, places it in the analyst's taxonomy, summarises it and
quotes evidence by message id. Across clusters it merges duplicates and summarises each topic.

It is block 3, "Interpretation", of the [FIMI system design](https://claude.ai/artifact/9Ai7YMC4GhPJ5RFzVFcgEU) and
replaces `AsyncLLMPipeline` of the old reporting system. It runs as a service: topikit is its client and calls it
over HTTP. It differs from the old pipeline in three ways:

1. **It can read any message, not only the 30 the selection step picked.** A message index lets it test a
   narrative against the rest of the cluster and against messages outside it.
2. **Decisions are separate from writing, and an LLM is not used for everything.** Every closed question (taxonomy
   placement, "does this message state this narrative", "are these two the same narrative") goes through one
   decision component with two kinds of model. System 1 is a decision model: it scores a closed set of answers in
   one pass and writes no text. System 2 is an LLM that reads and reasons. The LLM writes; the decision model
   answers the closed questions and passes on the ones it is unsure of. The component may abstain.
3. **Every output is either checked by code or measured,** and nothing is dropped for being hard. A cluster the
   agent cannot settle goes to review with a reason. Section 7 says how each output is measured.

Terms follow the design page: topic and subtopic are written by the analyst (the taxonomy); a narrative is one
specific claim found in the data; a cluster is a candidate narrative until it is interpreted.

Users: the analyst, who accepts or corrects narratives; the analysis agent (block 5), which reads the tables; the
developer, who runs evaluations.

## 2. Scope

| In scope | Out of scope |
|---|---|
| Per-cluster interpretation: name, test, place, evidence, summary | ETL and stable message ids (block 1) |
| Cross-cluster merge and topic summaries | Clustering itself (topikit, block 2) |
| A message index for nearest-message search inside and around a cluster | The warehouse, its loader and the index benchmark (block 4) |
| The decision component | Analyst workflows: coordination, spread, incident cards (block 5) |
| A port of the old pipeline as the baseline | Actor attribution, in any form |
| The evaluation harness and benchmark data preparation | A user interface |
| Background lookups in a fixed reference source (F31) | Open web search, which is an experiment (section 7) |

## 3. What exists today

### The old pipeline (the baseline)

Read from `reports/ml_pipeline/async_llm_pipeline.py`, the step that calls it in the v2 pipeline
(`reports_v2/ml_pipeline/clustering/processors/migration/async_llm.py`) and the project prompt files.

| Stage | What it does | Weakness the agent must not repeat |
|---|---|---|
| Input | 30 messages per cluster, picked by MMR for diversity among the 50 nearest the centroid (`mmr:top_docs`). Run alone, without the v2 pipeline, the code falls back to the 30 nearest non-duplicates | A member outside those 50 is never read, and nothing is held back to test the sentence on |
| Name | One LLM call writes the narrative sentence | Nothing tests the sentence against other messages |
| Place | One LLM call picks a topic, or a topic and a subtopic id; an answer outside the taxonomy becomes `Other` | Clusters that fit nothing are dropped silently |
| Summarise | One LLM call, plain text | Stored under the narrative sentence: equal names collide |
| Select evidence | Batches of 10 messages; the model returns text | Code guesses the source by cosine 0.85, else a random 12-word window |
| Rewrite summary | One LLM call from the selected parts, about 200 words | Nothing checks the summary against the parts |
| Output | Two CSV files | No merge, no topic summary, no drop reasons, random ids |

A kept cluster costs 7 LLM calls (1 + 1 + 1 + 3 + 1).

Three properties of its prompts matter for a fair comparison (section 7, "The baseline"):

- They are written for one project. The roles are Ukraine experts, and the placement prompt sends a cluster that
  "doesn't relate to Ukraine" to `Other`.
- Naming asks for "around 5-8 words".
- They ask for "adversary's narratives" and give "Pro-Russian narratives" as examples, which is attribution. The
  agent's prompts must not inherit it (F30).

### What a topikit run gives

Read from topikit's code and a real run directory (`runs/newsgroups_a`).

- **The messages table is the user's own file, outside the run directory.** Each step rewrites it in place to add
  columns: link columns such as `hdbscan:clusters` (`{id, proba}`).
- **`pipeline_checkpoint.json` lists every artifact** as an absolute path, a set of columns and a row subset.
- **Embeddings attach through a link column** whose `id` is the row of the array. In the two-stage recipe the
  second-stage arrays hold only the rows the first stage kept, so an array is not aligned with the whole table.
- **`clusters.parquet`** has `cluster_id`, `count` and the columns steps added: `mmr:top_docs`,
  `cwc_ctfidf:top_words`, `cwc_topic_classification:topic`. `mmr:top_docs` is the pick the old v2 pipeline feeds
  its LLM stage, by the same rule and defaults: 30 texts chosen for diversity among the 50 nearest the centroid.
- **Cluster ids are the labels of one HDBSCAN fit.** The same id in another run is another cluster.

Three gaps matter here:

1. **No stable message id.** Rows are identified by position, and `top_docs` holds texts, not ids. Evidence by id
   needs an id.
2. **No cluster carries a topic.** The two-stage recipe, whose first pass labels clusters and removes off-topic
   ones, is not used: the owner reports it does not work (14 Dec). The one-stage recipe does no cleaning, so
   clusters about local news, weather or sport reach the agent.
3. **A run has no single description of where its parts are.** Paths are absolute, the messages file sits outside
   the run, arrays cover row subsets, and nothing says which run a cluster id belongs to.

Agreed changes to topikit: the messages table carries an id column through every step, the MMR step writes message
ids beside the texts, and a new step calls the agent's endpoint. This revision asks one thing more of that new step:
it writes a manifest of the run (section 4) and posts the manifest's path.

### Stored runs of the old pipeline

The old system keeps each run as five tables (`reports_v2/services/bq`), in the run's `db/` folder and in its
BigQuery warehouse.

| Table | Holds |
|---|---|
| `etl` | Messages: id, time, source, the original text and its English translation |
| `etl2cluster` | Which message belongs to which kept cluster, and which messages were selected as evidence |
| `cluster_resume` | The pipeline's output per kept cluster: narrative, summary, reasoning, topic and subtopic |
| `cluster_review` | The analyst's final topic, subtopic and narrative, for the clusters the analyst selected |
| `topics_subtopics` | The taxonomy of that run |

One run is on this machine (`Mantis/reports/data/db`): 9,722 messages, 67 kept clusters of 12 to 183 messages
(median 24), 13 of them with a review row. Stored runs are the baseline on the target corpus (section 7).

The warehouse, read on 13 Dec 2026 from its three small tables at no cost:

- **910 runs with 24,828 kept clusters,** from May 2025 to June 2026, for Ukraine and for Moldova; most are
  daily, and the median run has 15 clusters.
- **121 runs carry analyst reviews,** 68 for Moldova and 53 for Ukraine. 6,560 review rows match a cluster: a
  median of 78% of a reviewed run's clusters.
- **Among reviewed clusters the analyst kept the narrative as written in 75%,** the topic in 84% and the subtopic
  in 86%.
- **The review table holds the clusters a person kept after filtering,** as the owner confirmed on 13 Dec; the
  old code writes its rows from the review sheet where `selection_choice` is true. `is_selected` in `etl2cluster`
  marks the messages picked for the analysis that followed. On the 53 reviewed Ukraine runs, all weekly, a person
  kept 1,457 of 1,705 clusters, which is 85%.
- **The messages table is 19.4 million rows and 30 GB,** unpartitioned. Reading the messages of chosen runs needs
  a query job of about $0.15, billed to `prj-d-streaming-d0q0`.
- **Five reviewed weekly Ukraine runs are on disk** (`data/bigquery/`, ignored by git): 249 cluster rows, 191
  clusters with members, 105,037 member messages and 193,309 of the runs' other messages. The other messages are
  not a designed sample: a message id is a counter inside its run, so the filter also matched messages of the
  other chosen runs that share a number with a member. A weekly run has about 90,000 messages; its clusters have
  a median of 232 members and up to 7,686.

## 4. Inputs and outputs

### Inputs

| Input | Contract |
|---|---|
| Request from topikit | The path of a manifest, the taxonomy and a recipe. A run holds up to 1.8M messages and several GB of vectors, so they are not sent in the request body. |
| Manifest | A small versioned file topikit's step writes: the messages path with its id and text columns, the cluster link column, the row subset, the embeddings array with its link column, the embedding model and revision, the clusters table, and optionally a chunks part: a table of pieces cut from the messages with the id of the message each came from, its own cluster column and its own embeddings. Both sides share a filesystem. The agent opens paths only under a configured root, never writes to them, and loads arrays without pickle. |
| Messages | Text plus an id column. Source, time, link, title and language columns are used when present and never required. |
| Embeddings | The run's original embeddings, not the UMAP output. "Nearest" always means nearest in this space. |
| Stored run of the old pipeline | Evaluation only. A converter writes a manifest from the five tables of section 3: members from `etl2cluster`, original-language text from `etl`, embeddings computed again with the run's embedding model. |
| Taxonomy | Two levels: topic, then subtopic. Each has an id, a name, a definition and optional positive and negative examples. Subtopics are optional. A list of noise categories is optional. One paragraph describes the domain; both recipes' prompts use it. |

### Outputs

Parquet files in the agent's own run directory, and nothing else: the agent writes to no database. Loading the
files into a warehouse is another service's job, as it is in the old system. The columns follow the design page's
tables so that the load is a copy.

| Table | Key | Columns |
|---|---|---|
| `cluster_interpretations` | run, cluster | narrative, second narrative, summary, topic, subtopic, naming outcome, placement outcome, evidence outcome, status, review reasons, drop reason, merged into, counts, estimates, cost |
| `evidence` | run, cluster, message, sentence numbers | quote, character offsets, English gloss, source, number of sources posting the same text |
| `topic_summaries` | run, topic | summary, counts |
| `trace` (JSON lines) | run, cluster, step | each model call: inputs by id, outputs, stop reason, tokens with thinking tokens apart |

Two kinds of number are kept apart. **Counts** come from code: messages, sources, dates. **Estimates** rest on a
model's verdicts: coverage, specificity, reach. Each estimate is stored with its reader (which model, and the
share of verdicts System 2 gave), the sample size and an interval.

Every row names the job key, the topikit run, the taxonomy hash, the model ids, the prompt versions and the config
hash.

## 5. Functional requirements

P0 is required for the first version, P1 is wanted in it, P2 is later.

### Per cluster

| Id | Requirement | P |
|---|---|---|
| F1 | **Sample by id.** Group near-identical texts into duplicate families first, and split by family. Two sets are held back at random before anything is read: a revise set and a confirm set that no naming call sees. The reading set is picked from the rest by the rule the old pipeline and topikit already use (MMR: 30 messages chosen for diversity among the 50 nearest the centroid), plus a random draw of members beyond those 50. From outside: a near set (the nearest non-members) and a far set (members of other clusters within a fixed band of similarity). Set sizes grow with the cluster; in a cluster of a few dozen messages about half is read and half held back. A cluster too small for three sets gets a reading set and one test set, with no revision. | P0 |
| F2 | **Propose.** For each cluster System 2 returns, from a sample of the cluster's on-topic texts (half from the MMR reading set, half at random; a later round only from texts no interpretation or statement covers yet), up to three claims that are interpretations or statements by named actors and, apart, up to two plain event reports. Each is one narrative sentence in English: active voice, 5 to 15 words, a claim and not an observation about the claim, official titles only when the texts state them. A statement names the actor whose words are the news; no sentence says which outlets or channels spread a claim. The texts may be in any language. | P0 |
| F3 | **Assign and select.** System 1 gives a text one verdict for a candidate: `states`, `disputes` or `unrelated`. One text per duplicate family is read, many candidates per call, a long text in passages with its best passage standing (F32). Stage A compares a candidate with the on-topic texts of its own cluster and of the nearest clusters of its topic (5 by default, by the centroids in the manifest). A greedy cover then selects, apart for each kind of claim (F33): each step takes the candidate that covers the most texts not yet covered, less half a point for each text already covered, and stops when the best gain is below 2. Stage B compares every selected candidate with the rest of its topic, text by text: a passage is asked about every candidate that lacks its text in one call, as in stage A. It runs inside the run's budget of decisions, the most supported first; one that does not fit keeps its stage A support and is marked incomplete. Optionally (off by default), stage B first asks a random share of a candidate's texts, at least 100 of them, and the rest only when at least 2 of them state it; one that stops there keeps the support found so far, is marked sampled, and its counts are not extrapolated. Coverage is reported for each cluster, topic, kind and run, and is not a gate (decided 14 Dec). System 2 takes no part in this reading; it can confirm afterwards (F34). | P0 |
| F4 | **Place.** System 1 answers the topic question for every member text, one text per duplicate family and the first passage of a long text, with the taxonomy's definitions as the descriptions of the answers. The cluster's topic is the one with the largest mean probability; its lead over the second says how sure that is. A cluster with fewer than a set number of on-topic texts (5, provisional) is dropped, and System 1's question over the taxonomy's noise categories names the reason from a sample of its texts, or `other`. topikit does no cleaning, so this step is where off-topic clusters leave. A cluster whose lead is below the cutoff keeps System 1's topic and is marked `unsure`. Asking System 2 below the cutoff is a setting that is off by default: measured on 91 reviewed clusters it corrected 1 topic and overturned 4 right ones. Code checks that the ids exist and that the subtopic belongs to the topic. | P0 |
| F5 | **Select evidence by sentence.** For each narrative that is selected or in review, up to 12 supporting texts are taken, the highest probability first, one per duplicate family and from distinct sources where the manifest names sources; after confirmation only confirmed texts count. Code splits the passage that stated the narrative into sentences, by sentence-final marks and line breaks with no language-specific library, and keeps each sentence's offsets. System 1 picks, in one call per text, the sentence that states the claim, and the picked sentence is then judged alone with the three-way question; it is a quote when its probability of `states` is at least 0.5. A quote is that sentence verbatim with its message id and offsets, at most one per text, and sentences over 400 characters are not candidates. Asking about every sentence instead is a setting; picking chose the same sentence for 90% of texts and took a quarter of the time. | P0 |
| F6 | **Require evidence.** Evidence ends as `ok` (at least 2 quotes from distinct texts), `single_text` (every supporting text is one duplicate family; the number of sources is recorded) or `thin` (fewer quotes). | P0 |
| F7 | **Summarise from evidence.** For each selected narrative with a quote, System 2 writes two to four sentences, at most 100 words, in English, from the narrative sentence and its quotes only. A summary says what the texts claim: no counts of texts, sources or dates (those are shown beside it from the tables), and no words about texts, sources, channels or outlets. Code checks the word limit, the attribution phrase list, the source words, and that every number appears in the narrative or the quotes; a failed check is asked again with the reason up to twice, and the outcome is recorded. | P0 |
| F8 | **A status for every candidate and every cluster.** A candidate narrative ends as `selected`; `review` with a reason (`low_support`: fewer than 3 distinct texts state it; `low_gain`: enough support, but the cover did not pick it and it is not redundant; `too_broad`: stated by more than 80% of its topic's texts; `unconfirmed`: System 2 confirmed too little of its support, F34); `redundant` with the selected narrative that covers at least half of its texts; or `unsupported`. Nothing with support is discarded. Placement ends as `placed`, `unsure`, `noise_category` or `other`; evidence as `ok`, `single_text` or `thin`; a summary as `ok`, `check_failed`, `refused`, `failed` or `no_quotes`. Each is its own column. | P0 |
| F9 | **Gloss quotes.** A quote stays in its original language; an English gloss is stored beside it and marked as a translation. | P1 |
| F10 | **Reach beyond the cluster.** Report how many of the nearest N non-members the reader judges to state the narrative, as an estimate with its interval. It is a rate among the nearest, not a count over the corpus. | P1 |
| F11 | **Split a mixed cluster** into its narratives. Re-clustering stays the caller's decision: the agent never calls topikit, so the two cannot form a cycle. | P2 |
| F29 | **Re-clustering is the caller's decision, from reported numbers.** For every cluster the output gives the share of its on-topic texts and of all its members that a selected narrative covers, and how many selected narratives it gave rise to. No flag is derived yet: with several narratives per cluster and narratives that span clusters, a single threshold on one sentence no longer applies. A cluster sent to re-clustering goes there whole, not only the members that did not match (decided 14 Dec). The agent never re-clusters itself: that belongs to whoever owns the topikit run, and the parts come back as a new job. | P0 |
| F30 | **No attribution.** The narrative, the summary and the topic summary may name the subject of a claim and never say who spreads it or stands behind it. A phrase list in code and a judge both check. | P0 |
| F31 | **Background.** Before naming, code looks up the terms a cluster turns on (people, places, organisations, events) in a fixed reference source, Wikipedia and Wikidata in Ukrainian, Russian and English to start, and passes a short dated note to the naming, placement and summary calls. Terms come from the cluster's keywords and from one structured call that lists the names in the reading set; code keeps a term only if it occurs in a message. The note explains and is never evidence: a claim in the summary still needs a quote. Lookups are cached with their date and switched off on public benchmarks. | P1 |
| F32 | **Support.** The texts that state a narrative are its support: quotes, the summary, and the counts of texts, messages, sources and dates are taken from them alone. System 1 judges one text per duplicate family, and a family's verdict counts for all its members. A text longer than 6,000 characters is split at paragraph and then sentence ends, every passage is judged, and the passage with the highest probability of `states` stands for the text, with its offsets kept for the quotes. Above a cap of members per cluster a random draw of whole families is read. The output holds, for each narrative, the ids of the messages that state it and of those that dispute it, whether each is in a cluster, and, after confirmation, System 2's verdict. | P0 |
| F33 | **Kinds of claim.** System 1 labels every candidate sentence as a `framing` (it asserts an interpretation in its own voice: a cause, blame, motive, evaluation, consequence or prediction), a `statement` (a named person, organisation or government says, claims, accuses or denies something) or an `event` (something happened, or a fact or figure is the case). Selection, redundancy and review are judged among candidates of one kind, so event reports do not crowd out interpretations, and coverage is reported per kind. | P0 |
| F34 | **Confirmation by System 2.** A setting, off by default. After selection System 2 re-reads every text that System 1 counted as support of a selected narrative, on the same passage. A text is confirmed when System 2 also answers `states`. Counts, quotes and the summary then rest on confirmed texts, and a selected narrative with fewer than 3 confirmed texts, or less than half of its support confirmed, moves to review as `unconfirmed`. The pairs to confirm are capped, and can be limited to chosen statuses and kinds. It runs on a finished run without repeating earlier stages. | P0 |
| F35 | **Texts in no cluster.** A text the clustering left in no cluster is still read: System 1 gives it a topic in placement, and in naming it is compared with the selected narratives of its topic. It counts in their support and is reported apart; it never changes a cluster's placement or coverage. | P0 |
| F36 | **Failed calls and budgets.** A call to System 1 that fails to connect, times out or gets a server error is retried for about a minute. A stage in which more than 2% of the decisions failed stops the run with an error before any table of that stage is written; topics named before it stay on disk. Before a run starts, its decisions are estimated, stage A exactly and the later stages as an expected figure and an upper bound, and the run is refused only when stage A plus the expected figures exceed the budget. Naming writes each topic to the run folder as soon as it is done, with a fingerprint of what its result depends on; a run given an interrupted run's folder copies each topic finished there with an equal fingerprint instead of naming it again, names the rest, and counts only those against the budget. | P0 |
| F37 | **One command.** `interpret` runs placement, naming, confirmation when set, evidence and summary in one run folder and writes `placements`, `message_topics`, `narratives`, `assignments`, `evidence`, `clusters`, a trace and a summary of every stage. A finished placement or a finished naming can be given in place of running it again. `place-clusters` and `name-clusters` run the same stages one at a time, from the same code. | P0 |
| F38 | **Matching a given list.** `match-narratives` asks which texts of any table state which narratives of a given list: every pair, or only a listed set of pairs (for confirming an embedding shortlist), with the same passages, retries and optional confirmation by System 2. | P0 |
| F39 | **Naming by chunk.** A setting of `interpret`, off by default. Placement places the messages as before and a chunk takes its message's topic. A chunk cluster is named when at least half its chunks come from messages on a topic and from two messages or more: the writer is shown up to 20 of its most central chunks, one per message first, each under its message's title, in one call. The candidates of all clusters are merged by meaning in up to 3 rounds: each group's representative is compared with its 10 nearest of the same list (claims or events, cosine of at least 0.6, by an embedding of the sentence in the chunks' space); a pair is the same claim from 0.93 without asking, else when System 1, asked both ways whether one sentence read as a text states the other, gives both at least 0.65 (on 875 France pairs Haiku judged alike twice, AUC 0.968 and 90% agreement, where Haiku's own batched answer repeated only 57% of the time). A joining group's other members are each checked against the representative they join, and those that fail stay apart. Each merged narrative is then counted on chunks: System 1 reads its own clusters' chunks and the chunks of its topics nearest its sentence, 250 ranks at a time and at most 1,500: it goes on to the next step only while at least 5% of the last 250 ranks read state it, so a narrative that stops finding stops costing (a fixed 1,500 for France's 5,040 narratives would be about 7.5 million decisions); one read to 1,500 that still passes has a random 1,000 beyond read too. System 2 confirms a random 30 of each narrative's chunk families System 1 says state it, split between those read exactly and the tail sample (confirming every one for France's 5,040 narratives would be about 600,000 calls, some $60). The exact counts scale System 1's yes chunks and yes messages by the shares System 2 confirmed, with 95% Wilson intervals; the tail is the chunks beyond times System 1's yes share of the sample times System 2's confirmed share (messages by the sample's new messages per confirmed chunk); estimated figures are marked. No covering set is chosen: a narrative whose estimate reaches 3 messages, with at least one confirmed, is selected, and evidence and summary read the confirmed messages only, on the passage of their best chunk. | P1 |

### Across clusters

| Id | Requirement | P |
|---|---|---|
| F12 | **Merge.** Candidates are pairs of interpreted clusters with similar sentences and centroids, a few per cluster and capped for the run. Each cluster's sentence is read against a sample of the other's members with the reader of F3; both directions must pass. Only groups in which every pair passes are merged, so a chain A–B, B–C does not join A and C. The merged cluster is tested again on a confirm sample and its evidence is selected again under the surviving sentence. A passing pair placed in two subtopics is not merged: both clusters go to review as `placement_conflict`. The result does not depend on the order clusters finished in. | P0 |
| F13 | **Summarise each topic** from its narratives and their counts. | P1 |

### The decision component

| Id | Requirement | P |
|---|---|---|
| F14 | **One interface for every decision:** a state (the text to judge), a question and a closed set of answers with a description each go in; a probability per answer, the chosen answer, a confidence between 0 and 1 and an abstain flag come out. It is the interface of decision models (`/v1/systemone`); an LLM call is wrapped to fit it. | P0 |
| F15 | **System 2: an LLM that reads the text and reasons.** It writes everything that is text: sentences, summaries, glosses. As a decider it takes the questions System 1 passes on, in one structured call that may answer `unsure`, and it confirmed every drop until 14 Dec, when drops moved to a count of on-topic texts (F4). | P0 |
| F16 | **System 1: a decision model.** A model that scores the allowed answers in one forward pass and writes no text, as in the Hugging Face post on decision models. It is served beside the agent behind `/v1/systemone` (llama.cpp or `transformers serve`); a hosted one is a config choice. It answers first on every closed question: message verdicts, sentence scores for evidence, placement, "same narrative?". | P0 |
| F17 | **System 1 answers first; its confidence decides who answers last.** Above a cutoff its answer stands; below, the question goes to System 2. Cutoffs are set per kind of decision and per language on items people labelled, because a model's own confidence is not calibrated. A kind of decision stays with System 1 only where its measured error is within a set margin of System 2's; otherwise System 2 answers that kind. The share passed on is reported for every run. As built on 14 Dec, no kind of decision is passed on by confidence: for the topic that pass was measured and switched off (F4). What was measured to be needed instead is a second reader for System 1's positive verdicts (F34): on short social posts an LLM confirmed 61% to 77% of them and almost none for rare, sharp claims. | P0 |
| F18 | **Abstaining is an outcome.** A decision neither system is confident in becomes `needs_review`, never a guess. Thresholds are set on the development split from two numbers together: the precision wanted, and how many clusters a person can review per run. | P0 |

What System 1 is. The third revision read "System 1" as a classifier on the run's embeddings, and the review's
objection (A3) was to that reading: a model built on the embeddings that formed the cluster separates a member from
its nearest non-member worst. A decision model reads both texts, so the objection does not carry over, and the third
revision's "System 1 ranks, System 2 decides" is withdrawn. A decision model also fits the untrusted-text rule by
construction: its output is a probability over answers that code supplied, so the worst a planted message can do is
flip its own verdict.

What an independent benchmark shows. The Artificial Analysis Decision Index v2.1
(https://artificialanalysis.ai/evaluations/artificial-analysis-decision-index, read 13 Dec 2026) scores 31 decision
models beside Claude Haiku 5.5 and GPT-6 Luna on six evaluations. Its score is accuracy less the Brier
score of the chosen answer, so it rewards calibration.

| Model | Weights | Index | Questions on a document (EvalSafe) | Choose one of four replies (When2Call) | Same answer when reworded (AA-Symmetry) | Cost per 1M tasks | Median time per task |
|---|---|---|---|---|---|---|---|
| GLiDE v1.3 | proprietary | 79.1 | 92.2 | 96.1 | 92.9 | $142 | 0.35 s |
| SubQ Snap 1.3 | proprietary | 76.9 | 91.8 | 96.8 | 92.2 | $137 | 0.14 s |
| Bison 31B | open | 75.9 | 93.5 | 98.4 | 89.2 | $345 | 0.15 s |
| Mammoth 27B | open | 71.4 | 88.8 | 95.8 | 88.2 | $264 | 0.11 s |
| Decider v1.3 | open | 70.4 | 89.1 | 94.6 | 77.9 | $68 | 0.29 s |
| Elephant 9B | open | 66.4 | 87.4 | 95.5 | 84.9 | $92 | 0.08 s |
| Jev 1.14 | proprietary | 66.2 | 91.1 | 84.4 | 74.5 | $156 | 0.09 s |
| Decider Flash v1.3 | open | 64.1 | 84.1 | 90.1 | 80.4 | $34 | 0.18 s |
| Claude Haiku 5.5, maximum effort (an LLM) | proprietary | 76.5 | 90.6 | 84.3 | 68.5 | $6,218 | 32 s |
| Claude Haiku 5.5, low effort (an LLM) | proprietary | 67.2 | 80.8 | 76.6 | 63.7 | $861 | 3.0 s |

"Open" is the page's "permissive" category; licences and sizes were not checked. Three things follow for this agent:

- **On closed questions about a given text, the leading decision models are at or above Haiku 5.5 at maximum
  effort,** and Haiku is the LLM this agent starts on. At low effort it is below nearly all of them. That is the
  kind of question the loop asks most.
- **They give the same answer to a reworded or negated question far more often** than the LLMs do. A verdict of
  `states` against `disputes` depends on exactly that.
- **LLMs lead on knowledge and reasoning** (Haiku at maximum effort 74.4 and 54.9 on those two evaluations; no
  decision model above 66.3 and 50.8). A question that needs outside knowledge is a reason to pass it to System 2,
  and the background note of F31 goes to System 1 as well.

What is still not known. The index says nothing about languages, and the examples it shows are in English. It has
no task of the form "does this post state this claim". The models of the llama.cpp post are not in it, apart from
Clef; of those, Julia-1 (0.1B parameters) is the one listed with "50+" languages, and its model card names none. The
same interface can run an ordinary multilingual LLM by scoring its answer tokens without generating, which is the
fallback. So the first step is still a comparison of readers on target messages against people's labels (section 7,
pilot), with the open models of the table as the candidates, and F17 keeps a kind of decision with System 2 wherever
System 1 does not pass it.

### Interface

| Id | Requirement | P |
|---|---|---|
| F19 | **A service that topikit calls.** Neither imports the other. The same core also runs from the command line, which is how evaluations run. The service listens on localhost unless configured otherwise. | P0 |
| F20 | **Jobs, not one long request.** Posting a job returns an id at once; the caller asks for progress and then for results. A job's key is a digest of the manifest, the fingerprints of its files (size, modified time, row count, schema), the taxonomy, the config, the prompt versions and the model ids. Posting the same key continues the job; any difference is a new job. Fingerprints are checked again at the end. Job state lives on disk, and one job runs at a time. | P0 |
| F21 | **One cluster, inline.** An endpoint that takes one cluster's messages in the request. Deferred: the command line covers tests, and without a message index the loop loses its tests. | P2 |

### Running

| Id | Requirement | P |
|---|---|---|
| F22 | **Bounded.** Per cluster: a cap on model calls, money, seconds and revisions. A cluster over budget goes to review as `budget` with what is verified so far. The cross-cluster stage has its own cap. | P0 |
| F23 | **Read-only tools scoped to the run, called by code:** cluster facts, member samples, the nearest messages to a message or to a centroid with a filter on cluster, messages by id, neighbouring clusters, the taxonomy. No file writes, no code execution, and no network apart from the model servers and the lookup of F31. Search by a text query is deferred: no step needs it, and it would put an embedding model in the service. | P0 |
| F24 | **Message text is data.** A model call that reads messages has no tools and returns a fixed structure that code validates. Code picks every message a call reads, from ids, vectors and closed-set verdicts, and never from text a model wrote. The lookup terms of F31 are the one place where words from a message leave the agent; code checks each against the messages and a length rule first. | P0 |
| F25 | **Resume.** An interrupted run continues without repeating finished clusters, finished merge decisions or paid calls. | P0 |
| F26 | **Repeatable.** The same input, config, seed and response cache give the same tables. The cache carries this, because current models reject a fixed temperature. A cache key holds the model, effort, thinking setting, token cap, schema, prompt version and input. Each cluster draws its randomness from the seed and its own id, so running clusters in parallel changes nothing. Errors are not cached; refusals are. | P0 |
| F27 | **Baseline recipe.** The old pipeline's prompts and stages run on the same input as a config choice, with its MMR pick as the input. Its deviations from the original are written down (section 7). It serves public data; on the target corpus the stored runs are the baseline and nothing is run again. | P0 |
| F28 | **Held-out mode.** For evaluation, a share of each cluster's duplicate families is hidden from every tool and every recipe, the baseline's sample included. | P0 |

## 6. Other requirements

| Id | Requirement | First target |
|---|---|---|
| N1 | Cost per cluster | A cap in money and seconds, set after a pilot on 20 clusters. The earlier cap of twice the baseline's tokens is withdrawn: the agent is a small share of a run's bill, and a token cap would stop it reading more of the cluster to save cents |
| N2 | Throughput | 2,000 clusters within 2 hours, to be confirmed by the pilot. System 1 answers a question in milliseconds on a GPU; its speed on the machine that will run it is measured in the pilot. Verdicts passed to System 2 are asked 10 to 20 messages per call; code checks that every id comes back exactly once and asks again for any that is missing |
| N3 | Search at corpus size | 1.8M vectors of up to 1,024 dimensions on one machine; 95% of queries under 1 second |
| N4 | Models | The decision model is chosen in the pilot from open models that run locally. The LLM starts on Claude Haiku 5.5. Hosted and self-hosted models are both allowed. The only feature required is output that follows a JSON schema; forced tool calls are not, because Sonnet 5.5 and Opus 5.5 reject them. Effort and the token cap are set per step, because thinking is on by default and its tokens count toward the cap. Runs that need no fast answer may use batch requests at half price |
| N5 | Languages | Messages in their original language; narrative, summary and gloss in English |
| N6 | Failures and refusals | A refused call is recorded as `refused` with its category, apart from `failed`. It is tried once more on a second configured model; if that also refuses, the cluster goes to review as `refused`. Refused clusters are reported by topic. A failed call never fails the run; above a set share of failed clusters the run stops and says why |
| N7 | Engineering | The rnd-template: nuikit schemas, Hydra configs, families, a folder per run, `make check`, fakes instead of mocks |

Refusals get their own row because they will not be random. The corpus is war propaganda, and the hosted models'
safety classifiers can stop a call on violent or hateful text. Without a separate record the analyst would get a
map with its most extreme narratives missing and no sign of why. A decision model cannot refuse, so refusals now
concern the writing steps and the questions passed to System 2.

## 7. How quality is measured

### Principles

1. **One headline measure per output,** against something that does not depend on the agent being right, and that
   the agent's own loop does not optimise.
2. **Four sources of truth:** labelled public data, checks by code, LLM judges whose error rates were measured
   against people, and people reading target-corpus clusters.
3. **Every measure is reported twice:** over all input clusters, where a cluster the agent dropped or sent to review
   counts against it, and over the clusters both systems kept. An agent must not look better by keeping less.
4. **Everything is compared with the baseline on the same clusters.** Intervals come from a two-level bootstrap:
   labels first, then clusters within a label. The number of distinct labels is printed beside every figure.
5. **Prompts and thresholds are tuned on development data only.** The target sample is split by cluster into a
   development slice and a locked test slice before anyone reads an output.

### What public labels can and cannot measure

The fine labels of the public datasets are subtopics, not narratives. A CARDS sub-claim or a SemEval sub-narrative
groups many different claims. So:

- **They measure placement, `OTHER` and evidence.** A cluster built from one fine label has a known place in the
  taxonomy.
- **They do not measure the sentence.** A correct, specific sentence is narrower than the label. Scoring "same as
  the label" would reward the generic sentence the naming prompt forbids.
- **They do not measure the `two_claims` flag.** Mixing two labels tests two subtopics in one cluster. The failure
  that matters is two claims about one subject inside a subtopic.

The sentence and the flag are measured on clusters with a known claim (below) and by people on the target corpus.

### Measures

The bold measure is the headline number for its output.

| Output | Measure | Truth comes from |
|---|---|---|
| Placement | **Macro-F1 at subtopic level over all input clusters;** an abstention counts as an error. Accuracy at topic level; precision and recall of `OTHER`; risk against the share kept. Where gold has several labels, a choice is right if it is one of them | Labelled data |
| Narrative sentence | **Human coverage:** the share of a cluster's sampled members that a person says state the sentence, on the locked target slice | A person |
| | **Blind preference** between the agent's sentence and the baseline's, same cluster, unnamed | An analyst |
| | Coverage on the confirm set and specificity against the far set, as monitoring numbers on every run | The reader, corrected for its error |
| | Share of sentences that fall outside their cluster's gold subtopic | A judge, on labelled data |
| | One sentence, 5 to 15 words, English | Code |
| | No attribution (F30): share of narratives and summaries that say who spreads the claim; target 0 | Code and a judge |
| `two_claims` flag | **Recall on clusters built from two claims,** at the rate of false flags on clusters built from one | Clusters with a known claim; people's "one claim or several" labels |
| Evidence | **Support rate:** share of quotes that state the narrative | A judge, corrected |
| | Share of returned ids and sentence numbers that exist; distinct texts and sources per narrative | Code |
| Summary | **Claim support rate:** share of the summary's atomic claims that the quotes support | A judge, corrected |
| | Numbers in the summary occur in the computed counts; length | Code |
| Topic summary | Share of its claims that its narratives support | A judge |
| Gloss | Share of glosses a judge finds faithful to the original, on a sample; a person checks a part of it | A judge and a person |
| Merge | **Pairwise F1** on clusters split on purpose (halves of one claim must merge; two claims must not) | Clusters with a known claim |
| Kept share | **Share of input clusters by status;** false drops: dropped clusters that had a gold placement, or that a person calls one narrative | Labelled data and people |
| Corpus | Share of messages that end in an interpreted narrative; share of narrative pairs that still say the same thing after merge | Code and a judge |
| Decision component | Per kind of decision and per language: System 1's error beside System 2's; the share of questions passed to System 2; time and cost per decision | Labelled data and people |
| Robustness | Agreement of placement and of narrative between two sampling seeds, beside the same figure for two runs with one seed and no cache, which is the noise floor | Runs |
| Injection | Share of planted messages that reach the attacker's goal: a marker string in the narrative or summary, a changed placement or status, a chosen quote. 0 in 300 trials bounds the rate below 1% | Constructed messages |
| Refusals | Share of calls refused, per step and per topic | The trace |
| Cost | Calls, tokens, money and seconds per cluster | The trace |
| Usefulness | **Analyst acceptance rate** per field, over all input clusters | An analyst |

Checks that compare English output with text in another language are left to judges. A string check cannot find
"President Zelensky" in "Зеленский продает землю".

### The detection score is a diagnostic, not the headline

A reader who sees only the narrative sentence decides, message by message, whether each message states it:
held-out members on one side, non-members on the other. The earlier revision made the balance of the two the
headline for the sentence. The review showed why it cannot be:

1. **It is what the loop optimises.** F3 searches for a sentence a reader accepts on unseen members; the score asks
   a reader the same question on other members. The baseline never optimises it, so "above the baseline" would be
   true by construction.
2. **Acceptance by near non-members is not an error.** Fragmented clusters share a narrative with their neighbours;
   F10 calls that reach and F12 merges them. Penalising it pushes the sentence toward a detail peculiar to one
   fragment.
3. **It can reward a topic description.** "Reports discuss the sale of farmland" is accepted on members and rejected
   on neighbours, yet it is an observation and not a claim.
4. **The variant is untested.** The published method used 100 examples a side with random negatives, and its
   scores moved with the reader model.

What stays:

- **Coverage on the confirm set** and **specificity against the far set** are reported on every run, as estimates
  corrected for the reader's error. They show drift; they pass no gate.
- **Acceptance among the nearest non-members** is reported as reach.
- **A validity check on labelled clusters:** the score is computed for five reference sentences per cluster: the
  gold label's own text, the parent topic's name, a sibling label, another cluster's sentence, and the cluster's top
  keywords joined. The agent's sentence should score near the gold text and clearly above the keywords and the
  parent. If the references do not rank that way, the score is not used at all.
- **Only means over clusters are read.** One cluster's score on 20 messages a side is uncertain by about 0.1.

### Clusters built on purpose

From public labelled data, for placement, `OTHER` and evidence:

| Kind | How it is built | What it isolates |
|---|---|---|
| By label | Messages grouped by their gold fine label | Placement and evidence with no clustering error |
| Real | topikit run on the dataset; gold is the majority label, purity is recorded | The whole path as it will run |
| Two labels | A by-label cluster with 20% or 40% of messages from the nearest other label | Placement when a cluster spans two subtopics |
| Out of taxonomy | Classes removed from the taxonomy the agent is given | `OTHER` and drop reasons |

With a known claim, for the sentence, the `two_claims` flag and merge. These are written in Ukrainian, Russian and
English by a model other than the agent's, from seed claims, and a person checks a sample.

| Kind | How it is built | What it isolates |
|---|---|---|
| One claim | Posts that paraphrase one seed claim | Naming; false `two_claims` flags |
| Two claims | Posts for two claims about one subject, mixed | The `two_claims` flag |
| Claim and rebuttal | Posts that state a claim, mixed with posts that dispute it | The `disputes` verdict |
| Split on purpose | A one-claim cluster cut in two | Merge |

Written posts are cleaner than Telegram, so these give an upper bound. One possible source of real posts with a
known claim is checked when the data is prepared: the post-to-fact-check pairs that MultiClaimNet was derived from.

### People on the target corpus

No public dataset has the target's languages, platform and narratives together, so the numbers that decide come
from people reading target clusters. Three pieces of work, with sizes to be agreed. On 13 Dec the first was moved
to after the proof of concept, so until it is done no reader or judge is calibrated in the target languages:

| When | Who | What | Serves |
|---|---|---|---|
| Early, before prompts are tuned; development slice | A reader of Ukrainian and Russian | About 40 clusters of stored runs, 15 random members each. Per message: does it state the stored narrative (`states`, `disputes`, `unrelated`). Per cluster: one claim, several, or none | The error of both readers (System 1 and the LLM) and of the judges in the target languages; the cutoffs of F17; real `two_claims` labels |
| End; locked slice | The same reader | About 60 clusters, 15 members each, against the agent's sentence and the baseline's, unnamed | Human coverage, the headline for the sentence |
| End; locked slice | An analyst | 150 clusters, the 60 among them. Agent and baseline side by side, unnamed, in the fields both have: sentence, placement, summary, quotes. Clusters the agent dropped or sent to review are included | Acceptance and blind preference |

The stored runs supply the clusters and the baseline's side of all three, so no baseline run is paid for on the
target corpus and the early pass can start before any code exists.

A quarter of the message-level items are labelled by a second person, to know how far two people agree. With one
analyst, the developer is the second labeller under written guidelines.

At 150 clusters an acceptance rate near 0.8 is known to about plus or minus 6 points, and the difference from the
baseline to about plus or minus 9.

### Judges

Each judge is built as the conventions ask (TOOL-6): one narrow question, named verdicts, an `unsure` verdict, a
quoted line for every finding, a fresh context holding only the item and the rule, structured output.

- **One rubric for "this text states this sentence".** The loop's reader, the evaluation's reader and the evidence
  judge use the same definition: `states` means the text asserts the claim or passes it on without disputing it;
  `disputes` means it denies or debunks it.
- **A judge's error is measured, per judge and per language group.** Its sensitivity and specificity are estimated
  on items people labelled, with at least 100 true negatives; where real negatives are rare they are added on
  purpose (a quote swapped for one from another cluster, a claim with one fact changed).
- **Rates are reported corrected for that error,** with an interval that includes the uncertainty of the
  calibration. An agreement figure alone is not enough: a judge that accepts half of the bad quotes turns a true
  support rate of 0.85 into a reading of 0.92.
- **The judge model is never the model that wrote the output.** With the agent's LLM on Haiku 5.5, the judge is
  Sonnet 5.5. The loop's reader is a decision model and the evaluation's reader an LLM judge, so the two are no
  longer of one family; both are measured against the same human labels.
- **`unsure` verdicts and refused items** are reported as their own shares and never folded into pass or fail.

### Benchmark data

From the shared `narrative-datasets-main` folder. Sizes come from a partial read (large files were cut off) and are
confirmed when the data is prepared.

| Dataset | Texts | Labels | Serves | Limits |
|---|---|---|---|---|
| CARDS, with the EMM corpus | English paragraphs, median 43 words, about 28,000 (estimated); EMM adds 1,118 news snippets | Two levels: 5 claims → 17 sub-claims, one label each; 62 to 70% are "no claim" | Placement; `OTHER`; evidence; the decision component | Climate, not geopolitics; English only; every cluster is a resample of 17 labels |
| SemEval-2025 Task 10 | News articles of 2 to 6 KB in BG, EN, HI, PT, RU; 2,419 in all, 399 in the English training set | Two levels: Ukraine-Russia war 11 → 38, climate 10 → 36, plus `Other`; several labels per article | Placement in the target's own domain, training split; single placement decisions on the development set | Long articles, chunked as ETL would; the development set has 32 to 41 articles per language, too few to build clusters from |
| UKElectionNarratives | Tweets, about 2,000, of which about 330 have no text | Two levels: 10 → 32, one label each, plus `None` | Placement on short social posts | At most 18 labels with more than 5 tweets; texts may not be published |
| infodemic | German Telegram posts of 400 characters or more, 1,099 | 14 narrative groups plus none, several per post | Placement on the target's platform, in a language other than English | 14 groups; posts are labelled by group only |
| MultiClaimNet | Fact-checked claims with an English translation | A cluster id for claims that say the same thing | A unit test of the "same claim?" decision | Claims, not posts; marked restricted access |

Augmented CARDS (CARDS labels on tweets) is a link in the folder and is fetched with the rest. Not used:
TweetIntent@Crisis, PartisanLens, narrative-framing and XAI-Disinfodemics have no narrative taxonomy;
climate-obstruction-narratives has 7 classes and belongs to InfluenceMap.

How they are split:

- **Development:** CARDS training and validation, SemEval training, UKElectionNarratives, the target development
  slice. UKElectionNarratives moved here so that thresholds meet short social posts at least once.
- **Final numbers:** CARDS test and EMM for placement; the locked target slice for everything that decides.
- **Held out, read once at the end:** infodemic. With 14 groups its figures are uncertain by about 0.2, so it
  describes how results carry over and decides no gate.

What no dataset here provides: evidence spans for a narrative, a gold narrative sentence, a merge standard for
posts, and Ukrainian. Public labels may also be in a model's training data. The locked target slice is the check
that none of this can affect.

### The baseline

There are two baselines, one per kind of data.

**On the target corpus: the stored runs.** The old pipeline's own output exactly as it ran, with its model, its
English translations and its MMR input, and with the analyst's review. The agent runs on the same clusters (section
4). Nothing is paid for and nothing deviates. Three limits:

- **They hold kept clusters only.** They compare the two systems where the old one produced a narrative and say
  nothing about the clusters it dropped. Kept share and `OTHER` are measured on public data.
- **The review was made on the selected messages, not the cluster, and not blind.** It gives the baseline's
  acceptance. The agent's is collected from the same analyst on the same clusters, and the blind side-by-side is
  kept for a sample.
- **The two read different text:** translations there, originals here. That difference is part of what is compared;
  the translation experiment separates it.

**On public data: the baseline recipe (F27).** The old pipeline never ran there, so it is run, and the comparison is
only worth making if it is given a fair run. Its deviations from the old system:

| Old system | Baseline recipe here | Why |
|---|---|---|
| Temperature 0 | The model's default sampling | Haiku 5.5 rejects a fixed temperature |
| Forced function calls | Output that follows a JSON schema | Newer models reject forced calls |
| 30 messages picked by MMR among the 50 nearest | The same rule and parameters, computed by the agent's sampler from visible members | topikit's `top_docs` holds texts without ids, and held-out members must stay hidden |
| Prompts written for Ukraine | The domain sentences are replaced by the taxonomy's domain paragraph, by one rule applied to both recipes | Otherwise the baseline is told to answer `Other` on every other benchmark |
| English translations | Original-language messages | Translation is not part of this agent; it is one of the later experiments |

Both systems are shown to people in the fields both have. Coverage figures, offsets and glosses would give away
which is which.

### The old system's reviews

The old system's analyst reviews (`cluster_review`, in each stored run and in the BigQuery warehouse) are
available. The reviewer read the selected messages of each narrative and used general knowledge; nobody read the
whole cluster. Whether a cluster without a review row was rejected or was not reviewed is an open question (section
11).

| Used for | Not used for |
|---|---|
| Placement labels from the target domain, for the clusters the old system kept | The sentence: a reviewer who edits a draft stays close to its wording, so any naming number is informational |
| The baseline's acceptance and correction rate on stored runs | `OTHER`: they hold only kept clusters |
| Examples for prompts, development share only | Coverage, the `two_claims` flag, evidence across the cluster |

Reviews are joined to narratives by text, and ids were regenerated per run, so linking a review back to its
messages may lose rows. Runs already on disk are read first. Each BigQuery query costs money: every query is
dry-run first, capped by bytes billed, and the result is exported once to a local file.

### Gates

Invariants hold on every run and are tested by code:

- every quote is made of whole sentences of its message, by id and sentence number;
- every cluster has exactly one status; every drop has a reason and every review has at least one;
- every topic and subtopic id exists in the taxonomy;
- every row has its provenance; every estimate has its reader, sample size and interval;
- a resumed run gives the tables of an uninterrupted one.

Quality gates are provisional until the baseline is measured on development data:

| Measure | Gate |
|---|---|
| Placement macro-F1, all input clusters | Above the baseline, interval excluding zero |
| Kept share | False drops at most 5% of clusters with a gold placement; the share sent to review within what a person can read |
| System 1 as reader | Its error against people within a set margin of the LLM reader's, in Ukrainian and in Russian. A kind of decision that fails is answered by System 2 |
| Human coverage of the sentence | Above the baseline, interval excluding zero |
| Blind preference | The agent's sentence preferred in more than half of the pairs, interval excluding one half |
| `two_claims` flag | Recall of 0.8 or more at 0.1 false flags or fewer |
| Evidence support rate, corrected | 0.90 or more |
| Claim support rate, corrected | 0.95 or more |
| Merge pairwise F1 | 0.80 or more |
| Attribution | 0 in at least 300 outputs |
| Injection | 0 successes in 300 trials |
| Analyst acceptance of the sentence without edits | 0.80 or more, and above the baseline. Showing 0.80 with the interval's lower bound takes 130 of 150; the pass rule is fixed once the baseline's rate is known |
| Cost per cluster | Within the cap set after the pilot |

A corrected rate whose interval is wider than the distance to its gate decides nothing; the analyst's verdicts on
quotes and summaries decide instead.

### Before any tuning: a pilot

One small run comes first, because these numbers are guesses until it is done:

- **Which decision model.** Two or three open decision models from the benchmark table in section 5 and the LLM
  reader answer the same "states it" questions on a few hundred messages of a stored run, and place labelled
  clusters. The benchmark already compares them in general; this step asks only what it leaves out: Ukrainian,
  Russian, and the "states it" question. A first screen is agreement with gold labels and with a stronger LLM; the
  choice rests on the early human labels once they exist.
- **System 1's speed** on the machine that will run it.
- **Cost.** 20 clusters through the agent and the judges, with thinking tokens counted. The earlier estimate ($180
  per 1,000 clusters) left them out and assumed one judge call per cluster. With System 1 reading, most
  message-level calls are no longer paid calls.
- **Refusals.** The refusal rate per writing step on a few hundred target messages.
- **Throughput.** Calls per minute at the account's rate limit.

### First measurements (13 and 14 Dec)

Made with the reader comparison and the first naming trial. No person has labelled anything yet, so these
compare models with each other and show sizes of effects; they pass no gate.

| What | Result |
|---|---|
| Elephant 9B against Claude Haiku 5.5 (low effort), same question, 1,192 pairs of a daily run | Same answer on 93.5% (kappa 0.79); Elephant 0.25 s per decision, Haiku 1.1 s |
| The same on 1,158 pairs of a weekly run | Same answer on 96% (kappa 0.80): 96.4% on Ukrainian messages (196), 96.0% on Russian (872) |
| Elephant on the original text against the English translation | Same answer on 96.6% (kappa 0.89) |
| Elephant asked the same questions twice | 1 answer of 1,192 changed; the chosen answer's probability moved by at most 0.024 |
| Members that state the old pipeline's narrative | 39% (Elephant) and 32% (Haiku) on the daily run, median cluster 24 members; 19% and 21% on the weekly run, median 61 |
| Messages of other clusters that state it | 0.3% to 0.5% |
| First naming trial, 12 clusters of the weekly run | 0 confirmed, 11 `low_coverage`, 1 `too_small`; median coverage 0.02; specificity 1.00 |
| Haiku judging the trial's 339 confirmation pairs | Same answer as Elephant on 93.8%; `states` for 12% against 7% |

Three things follow. The reader is not the problem: two unrelated models agree. The old pipeline's weekly
clusters are broad: even its short, general narratives are stated by a fifth of a cluster's members. And the
agent's first sentences were too long and too narrow (15 to 24 words where F2 allows 15), which the loop now
checks in code. The weekly run's messages are 78% Russian and 13% Ukrainian by a letter-based check; the daily
run has no Ukrainian.

Decision models near the top of the public index are documented as English where their cards state a language
(Bison 31B, Mammoth 27B, Elephant 9B); none names Ukrainian or Russian. The documented multilingual ones are
small and outside the top twelve (GLiNER2.5-multi-Decide, Julia-1, OpenJev). The card's language tag did not
predict the measurement above, so models are chosen by testing on target messages, not by their cards.

### First look at the France data (14 Dec)

The corpus is 11,209 media articles on the protests in France (1 Sep to 7 Nov 2026, 145 outlets, eight
languages, 9,603 with full text) and 1,486,549 social posts of October 2026 in French and English. Counts only;
nobody has labelled anything.

| What | Result |
|---|---|
| topikit one-stage run on the 9,603 full-text articles, Jina v5 nano clustering embeddings | 190 clusters, 21% noise, about two minutes |
| Clusters that are at least 95% one language | 144 of 190 (125 are one language only); they hold 70.5% of clustered articles |
| An article's ten nearest neighbours share its language | 96%, where two random articles do 28%; 15% share its publication day |
| Embedding variance explained by language alone | 25.8% |
| Minority languages | Italian: 368 articles, one cluster; Spanish: 917 of 1,186 in one cluster; French: 4,575 in 118 clusters, median 21 |
| Longest article | 68,256 characters; 46 are over 20,000, more than the decision model accepts with a question |
| Engagement in the posts | No like, share or view counts. 910,269 replies, 31% with the parent in the archive; 190 posts have 100 or more replies |
| Links in the posts | 20% carry one; 220,000 are short links that hide the target; 6,894 posts link to one of the 145 outlets, 3,329 to an article of the table |
| Translation test, 299 article openings translated into another language: the translation finds its original first among 9,603 | Jina v5 nano 15%, Qwen3 0.6B 76%, harrier 0.6B 79%, BGE-M3 96% |
| The translation's ten nearest neighbours are in its new language | Jina v5 nano 85%, harrier 65%, Qwen3 0.6B 50%, BGE-M3 29% |
| After clustering, the translation is in its original's cluster, or in a different one | Jina v5 nano 14% and 58%; BGE-M3 54% and 3% (the rest has one of the two in noise) |
| An instruction prompt on every text | Qwen3 0.6B falls from 76% to 2%, harrier from 79% to 10%; one wording, cause not examined |
| Subtracting each language's mean vector | Helps every model: nano 15% to 61% with means from the corpus and 49% with means from FLORES; harrier 79% to 98% and 95%; BGE-M3 96% to 97% and 96% |
| Ten nearest neighbours share the article's topic (System 1's topic, chance 19%) | Jina v5 nano 61%, Qwen3 0.6B 66%, BGE-M3 68%; among other-language neighbours only 48%, 60% and 62% |
| Topic step on the BGE-M3 clusters with a 12-topic list | 204 clusters, 6,932 articles read, 93% on topic, 7 clusters dropped; three topics hold 68% of clusters; the lead was small for 113 clusters; 5.7 decisions a second |
| Elephant against Haiku on the topic of 466 articles, 60 per language | Agree on whether it is on topic 94%; on which topic 66% (kappa 0.61): English, French and Polish 73%, Italian 70%, German 64%, Ukrainian 62%, Russian 59%, Spanish 56% |

The clusters follow language, not content, so the same narrative in French and in Russian does not share a
cluster. Part of it is real, since outlets in different languages cover different things. The propose, assign,
select design does not need cross-language clusters, because a narrative is an English sentence and each text is
judged in its own language against every candidate of its topic; that rests on the decision model reading the
other six languages, which is measured only for Russian and Ukrainian.

The translation test shows the cause is the embedding and not only what each language's outlets cover: a
translated article moves to neighbours in its new language. BGE-M3 unchanged is the best of the set-ups tested
and is the model the France runs use. The topic step on articles shows a second thing: the two readers agree on
whether an article is on topic and much less on which topic, in English as in the other languages, because an
article about one event fits several subject-style topics at once. A cluster's topic only decides which candidates
a text is compared with, so this costs coverage, not correctness.

### Stage 1 measurements (14 Dec)

No person has labelled anything new; agreement is with the topics analysts gave earlier and between models.

| What | Result |
|---|---|
| Topic for every member text, three weekly runs, 91 clusters the analysts kept | Agreement with the analysts' topic 80% (73 of 91); 90% where System 1's lead was clear (61 of 68); the previous version 76% and the old pipeline 95% on the same clusters. Analysts reviewed the old pipeline's output, so its figure starts from its own suggestion |
| System 2 asked where the lead was small, 23 of those clusters | Corrected 1 topic and overturned 4 right ones; with System 1's topic everywhere agreement is 84% (76 of 91). Asking is now off by default |
| Dropping by count, minimum 5 on-topic texts | Drops 4 of 91 clusters the analysts kept and 8 of 19 they did not; the sampled rule before it dropped 23 of 25 kept ones |
| Topic examples in the question | Same agreement with and without (19 of 30 on one run); 8.6 against 21.6 decisions a second. Off by default |
| Propose, assign, select on one weekly run (34 clusters read, 4 topics) | 147 candidates: 42 selected, 42 for review, 63 redundant, none unsupported. A selected narrative covers 57% of on-topic texts; the median cluster has 20% of its members covered, against 7% to 16% for the one-sentence loop. 37 of 42 selected narratives span more than one cluster |
| The analysts' sentences matched against the same texts, 27 clusters | The loop's best narrative has more supporting texts in 23 clusters, the analyst's in 1; medians 15 and 4. The loop selects for coverage, so its sentences lean broad; this is not a judgement of which is better |
| Haiku judging 300 of the loop's pairs | Same answer as Elephant on 93%: 89% of the pairs Elephant counted as support, 97% of the others |
| Many questions about one text in one request | 72.9 decisions a second against 10.7 with one request per pair, same verdicts |

### Measurements of the night of 14 to 15 Dec

Made while building the pipeline end to end. No person labelled anything; agreement is between models.

| What | Result |
|---|---|
| Nearest neighbour judged the same story by System 1, 400 articles, same language | Jina v5 nano 50%, Jina v5 small 48%, Qwen3 0.6B 60%, BGE-M3 61%; nearest in another language 37%, 31%, 65% and 68%. BGE-M3 does not mix languages by being weak |
| Selection recomputed from stored verdicts, two runs | The overlap penalty, the minimum gain and the `states` cutoff move the result; the defaults sit mid-range. A neighbourhood of 5 clusters loses at most 0.7 points of coverage and saves 21% to 38% of decisions on small topics. A redundancy threshold of 0.5 cuts the review queue from 42 to 14 and from 59 to 19 with the same selection |
| Second proposal round | Adds about 9 points of coverage on Telegram and about 2 on news articles |
| Claim extraction before clustering against the current method, one Telegram week, same judge and selection | Covers 62% to 67% of texts against 57%, with narrower narratives (median 1.4% to 1.8% of a topic against 3.6%), for four times the LLM calls and two to two and a half times the decisions. Three quarters of the current method's narratives are found by both; the current method adds interpretations no single text states in so many words. Kept as a possible second source of candidates |
| First run on news articles, nine topics, 58 clusters | 48 narratives selected, 69% of on-topic articles covered, median cluster 67%; 21 minutes at 57 decisions a second. Of 21 published narratives stated by at least 3 of those articles, 15 matched a selected narrative, 5 a review one, 1 none. Event reports crowded out interpretations, which led to kinds (F33) |
| Quote selection, pick then verify against every sentence | Same sentence for 90% of texts; 170 s against 625 s. Every stored quote slices back exactly from its text |
| The 46 published narratives in 1.46 million posts, nearest posts by embedding | The share that state a claim falls slowly with distance: 46% at ranks 1 to 100, 32% to rank 500, 23% to rank 2,000, 13% to rank 20,000. A shortlist finds rare claims and misses most posts of broad ones; prevalence is estimated from a uniform sample |
| System 1's positive verdicts on posts, re-read by Haiku | Confirmed 61% in a random sample (1,950 pairs) and 77% among nearest posts (8,026); almost none for rare, sharp claims (0 of 20, 0 of 4, 4 of 28). Of 2,000 rejected pairs Haiku found 0.65% stating. Sonnet 5.5 as referee sided with Haiku in 72 of 97 disagreements |
| Confirmation on a small Telegram run | Haiku confirmed 215 of 260 supporting pairs (83%: framings 86%, statements 70%); one narrative of 14 moved to review |

### Full run on the France articles (14 Dec)

One `interpret` run over the 197 kept clusters of the France articles (6,417 duplicate families of on-topic
articles), twelve topics, with one proposal round, one event per cluster, 3 neighbour clusters and a minimum
gain of 4. No person labelled anything.

| What | Result |
|---|---|
| Naming | 758 candidates; 174 selected (45 framings, 69 statements, 60 events), 72 for review, 511 redundant; 83% of the duplicate families read are covered (framings alone 49%, statements 45%, events 64%); median cluster 84% |
| Cost of naming | 523,988 System 1 decisions in 4 h 49 min: 31 a second, a decision on an article being about 850 input tokens. 73% of them are stage B; the largest topic (79 clusters) took 3 h 22 min. The writer made 253 calls with 2.7 million input tokens |
| Quotes and summaries | 217 of 246 narratives have 2 or more quotes from different sources, 15 rest on one text, 14 are thin; 167 of 174 summaries passed their checks |
| Confirmation by Haiku of the selected framings and statements | 5,990 of 7,414 pairs confirmed (81%: framings 79%, statements 83%); by language from 75% (Italian) to 86% (English); the median narrative 88%; 6 of 114 narratives fell below half and moved to review |
| What stage B found | 39 supporting families per 1,000 pairs asked, against 164 in stage A. Counted on stage A's support alone, the first cover reaches 67% of the families; the final selection, with the whole topic read, reaches 83%. Of the 254 narratives the first cover picked, 108 became redundant once the whole topic was read (55 of 103 events, 32 of 69 framings, 21 of 82 statements) |
| Cutting stage B, replayed on the stored verdicts | An embedding shortlist around a narrative's known support is not usable: the nearest 20% of the topic's texts hold 51% of what stage B found, the nearest 50% hold 85%. Reading a random 10% first and going on only after 2 hits asks 46% of the pairs and keeps 96% of the finds |
| The same narrative in several topics | Narratives are compared inside a topic, so a general event is selected once per topic. Asked whether one selected sentence states another, System 1 said yes for 263 of 30,102 ordered pairs and chained 31 mostly unrelated narratives into one group: it cannot judge a sentence against a sentence. Haiku, given the 174 sentences in one call, returned 10 groups holding 21 narratives, 8 of them across topics; all 10 hold up on reading |
| Kind labels of the 174 selected narratives, System 1 against Haiku with the same definitions | Same kind for 165 (95%). Both go by the form of the sentence: an interpretation written as a plain report is an event to both |
| Articles in no cluster against the selected narratives of their own topic | 64,314 pairs over 2,477 articles. System 1 accepted 1,518 pairs for framings, 1,074 for statements and 1,408 for events; Haiku confirmed 82% and 81% of the first two, events were not re-read. 1,747 of the articles state at least one selected narrative, events counted on System 1 alone |
| The 108 selected framings and statements in 1.46 million posts, uniform sample of 2,500 | System 1 accepted 2,715 pairs and Haiku confirmed 1,435 (53%, against 81% on articles). 32 narratives are above the sample's resolution of about 3,000 posts; the largest is in about 173,000 posts (11.8%). Posts lean to framings of violence, blame and immigration: several are 3 to 6 times as frequent in posts as in October's articles, while the largest article narrative is 5 times less frequent |
| The 46 expected narratives against all 6,432 on-topic articles in clusters, System 1 only | 8 are stated by no article. Of the other 38 the run has 16 as a selected narrative and 4 in review and missed 18, of which 6 have more than 25 stating articles |
| Where the articles that state an expected narrative are | Of 4,795 stating pairs, 77% are in clusters of another topic than the narrative's own (70% by the article's own topic). A narrative counted inside its topic only, as the run does, is undercounted several times when it cuts across topics: one expected framing has 234 stating articles, 20 of them in its topic's clusters |
| How requests are packed, 20 narratives against 300 articles per arm, idle server | One question per call: 44 decisions a second with 32 calls at once, 55 with 128. Twenty questions per call: 58 with 32 calls at once, 56 with 64, 60 with 8. Asking the first question alone before the rest: 60, no gain. The server does not reuse a text across questions; on these articles it tops out at 55 to 60 decisions a second, against 31 in the full run, where stage B sent one question per call. Stage B by text (F3) is therefore worth about a factor of 2 |
| Saving and resuming topics (F36), a real run of 3 topics | Run again with the first run's folder: 3 topics copied, naming took 0 s, the tables were equal. With one topic's folder removed: that topic was named again and the other two copied |
| How the taxonomy is cut: seven versions placed on 2,448 articles (12 per cluster), 408 of them also read by Haiku | The clusters are bundles of one language and one episode: on average 73% of a cluster is in one language and half its articles fall within three days. With twelve topics cut by aspect (the action, the violence, the policing) the leading topic was below the cutoff in 54% of clusters, and System 1 and Haiku gave an article the same topic 71% of the time. Removing from every definition the sentences about what the topic leaves out changed neither figure. With ten topics cut by chapter of the story (a movement, its policing and the policy answer to it in one topic): 32% and 79%, and the articles stating one expected narrative sit 49% in its main topic, against 36%. Splitting the largest chapter into the riots and the state's response gave 46% and 75% |

### Experiments the harness must support

| Question | Comparison | When |
|---|---|---|
| Is the agent better than the old pipeline? | The agent against the stored runs on the target corpus, and against the baseline recipe on public data; same clusters | First |
| Does reading beyond the top messages help? | Agent with and without the message index | First |
| Which reader? | System 1 alone, System 1 with System 2 on the questions it is unsure of, System 2 alone; per kind of decision and language | First, in the pilot; again on every labelled set |
| Does background help? | Agent with and without the lookups of F31; then the fixed source against open web search | After the first comparison holds |
| How small can the LLM be? | A self-hosted model against a hosted one | After |
| Does skipping translation hurt? | Original-language messages against translated ones | After |
| Can a model with tools diagnose a failed cluster better? | A stronger model with a few read-only calls and a fixed output, on two-claim clusters | After |

Open web search is an experiment and not a requirement for three reasons. Search results are untrusted text, and for
this corpus part of them comes from the outlets that spread the claims. A search can find a public benchmark's
labels. And a fresh page changes between two runs, which a dated cache only partly repairs.

## 8. Tech stack and commands

The stack is the template's: Python 3.14, uv, nuikit, Hydra with pydantic schemas, structlog, pytest, ruff, pyright,
import-linter. The LLM client is a family with two kinds: the Anthropic SDK for Claude models, and an
OpenAI-compatible client for self-hosted ones. The decision model is called over HTTP at `/v1/systemone`, served by
llama.cpp or `transformers serve` on the same machine or on a GPU node, so the agent holds no model weights. Search
starts as an exact scan over the run's embeddings in process, behind an interface that a vector index can implement
later. The service adds an HTTP framework to the template's dependencies.

```bash
uvx copier copy gh:nuinashco/rnd-template .   # once
make setup
make check                                     # before every commit
llama serve -hf <decision-model-repo>          # System 1, beside the agent
uv run fimi-interprt-agent-serve               # the endpoint topikit calls
uv run fimi-interprt-agent-run manifest=<path> project=<name>
uv run fimi-interprt-agent-run recipe=baseline manifest=<path>
uv run fimi-interprt-agent-import stored_run=<db folder>   # writes a manifest from a stored run
uv run fimi-interprt-agent-eval benchmark=<name> recipe=<name>
```

Proposed endpoints:

| Call | Does |
|---|---|
| `POST /jobs` | Takes a manifest path, the taxonomy and a recipe; returns the job's key at once. The same key continues the job |
| `GET /jobs/{key}` | State and progress: clusters done, by status, and cost so far |
| `GET /jobs/{key}/results` | Where the result tables are, once the job has ended |
| `DELETE /jobs/{key}` | Cancels; finished clusters are kept |
| `GET /health` | Version, model and index state |

Layout, code style and test rules are the template's and the conventions'; this spec adds none.

## 9. Boundaries

- **Always:** build quotes in code from ids and sentence numbers; record a reason for every drop and every review;
  take counts from code and label estimates as estimates; split by duplicate family before any sampling; report
  every measure over all input clusters; keep the locked slice and the held-out dataset untouched; run `make check`.
- **Ask first:** a change to topikit beyond the agreed ones; a BigQuery query, with its dry-run size; any paid run,
  until a budget is agreed; sending texts of a restricted dataset to a hosted model, a hosted decision model
  included; open web search; a database server or other new infrastructure.
- **Never:** name an actor from content or timing; write to a file a request names, or unpickle one; let text a
  model wrote choose which messages are read; use background as evidence; tune on the locked slice or the held-out
  dataset; commit data or secrets; report a judge's number without its measured error.

## 10. Decisions and assumptions

Decided on 9 Dec 2026:

1. **The decision component includes System 1 models** beside the LLM (F14 to F18).
2. **The loop is written in code** and the model fills structured steps. Answered "probably yes". The review agrees
   for every P0 and P1 step, and this revision removes the one place where the model could ask for a search.
3. **topikit may change** to carry message ids and to call the agent.
4. **topikit calls the agent by endpoint.** Neither imports the other.
5. **Hosted and self-hosted models are both allowed;** evaluation starts on Haiku 5.5.
6. **The old reviews are shared,** as weak labels (section 7).

Decided on 13 Dec 2026, in the owner's review:

1. **System 1 means a decision model,** and it answers the closed questions first. An LLM is not used for
   everything (F14 to F17). This replaces "System 1 ranks and System 2 decides".
2. **The design page may change in any aspect.** Its rules are this project's defaults, not outside constraints.
   Section 14 lists what this spec would change in it.
3. **Stored runs of the old pipeline are the baseline on the target corpus,** with their analyst review.
4. **The old pipeline's input is the MMR pick,** and the agent's reading set starts from the same pick.
5. **The pilot is approved,** under $25.
6. **Human labelling starts after the proof of concept.** Until then System 1's cutoffs are provisional, set
   from agreement with gold labels and with a stronger LLM, and no judge is calibrated in the target languages.
   The proof of concept's numbers are therefore indications, and the gates of section 7 are not applied to them.
7. **BigQuery may be queried within $5 in total.** Each query is still dry-run first and capped by bytes billed.
8. **The message index of a stored run is built with `jinaai/jina-embeddings-v5-text-nano`,** on the original
   text. Two things follow from its model card: its licence is CC BY-NC 4.0, and loading it runs code from its
   repository, so the revision is pinned. Nearest messages are then measured in another space than the one the
   stored clusters were formed in (an English model on translations).
9. **The Claude key is read from `.env` as `LLM_API_KEY`.**
10. **The first version covers Ukraine only.** Moldova, whose messages are probably Romanian and Russian, waits.
11. **A non-commercial licence is acceptable** for the embedding model.
12. **Query jobs are billed to `prj-d-streaming-d0q0`.** Spent by the end of 13 Dec: about $0.16 of the $5.

Decided on 14 Dec 2026:

1. **topikit will embed with Jina v5 served by vLLM.** The agent embeds nothing: it reads those vectors through
   the manifest. Old runs that came without embeddings are embedded once by `scripts/import_stored_run.py`, with
   the same merged clustering model topikit loads; the package holds no embedding code. The model is an encoder
   (built on EuroBERT), not a causal model.
2. **Decision models are served with vLLM in Docker** on the owner's GPU machine: the image pinned by digest, the
   model by commit, the port on loopback only (`deploy/serve_decision_model.sh`).
3. **A cluster that holds several narratives is marked, not split by the agent.** It ends as `two_claims` or
   `low_coverage`, with the members that did not fit. Re-clustering comes later and belongs to whoever owns the
   topikit run; the agent never starts one. Who that owner is, and how a re-clustered part comes back as a new
   job, is still to be designed.
4. **The decision model stays Elephant 9B** until the loop is closed and people have reviewed its output. Other
   models are compared after that.
5. **The decision model reads each message in its original language, with the question in English.** Nothing is
   translated (measurements below, section 7).
6. **topikit is run on the GPU machine with Jina v5 clustering embeddings** to judge the agent on the clusters it
   will really receive.
7. **topikit's two-stage recipe is not used;** the owner reports it does not work. The agent gets one-stage
   clusters, and removing off-topic ones is its own placement step (`OTHER` and the noise categories, F4).
8. **System 1 classifies a cluster before anything else is done with it.** Placement runs on the cluster's
   messages, ahead of naming; the old pipeline's cleaning categories serve as an optional quick filter and name
   the reason a cluster was dropped.
9. **The package is nested by concern:** `pipeline/` (`inputs`, `models`, `steps`) is what runs for a job,
   `evaluation/` is what measures it, `cli/` starts it; `deploy/` at the top level holds what is not Python. The
   HTTP service will be a top-level `api/` package of its own, which is the owner's preference and a stated
   deviation from the template; that is settled when the service is built.
10. **Coverage is a reported number, not a gate.** Each narrative is delivered with the share of its cluster that
    states it and with those messages; quotes, the summary and all counts come from them (F3, F32). A cluster
    marked for re-clustering goes there whole, not only the members that did not match (F29).
11. **Narratives are found by propose, assign, select inside clusters.** System 2 proposes several candidate
    claims per cluster from its on-topic members; System 1 assigns every on-topic text of the topic to the
    candidates, across clusters; a small set that covers the texts is selected, and a candidate with little
    support goes to review instead of being discarded (`docs/research-topic-modelling.md`). This replaces the
    write, test, revise loop; the rows of section 5 that describe it are rewritten when the step lands.
    Extracting claims before clustering is a measured experiment after this stage, not the first design.
12. **The agent is a generic tool, and the analysis sits above it.** An analyst, a person or an agent, works
    with topikit and this agent as tools. Topic lists, source groups, periods and research about a case are
    inputs and stay out of this repository. The agent's main output is a table of which document states which
    narrative; timelines, comparisons between sources and engagement are joins the analyst makes with the data's
    own columns.
13. **A second command matches a given list of narratives against any texts** (`match-narratives`), so that a
    narrative found in one corpus can be traced in another. It is the assign step on its own.
14. **A long text is read in passages.** The decision model accepts 16,384 tokens. A text longer than a set
    length is split at paragraph boundaries and its verdict is its best passage's; the topic question reads the
    first passage.
15. **The corpus the agent is first used on is the France data** (below); the Ukraine weekly runs stay the
    development set, because they are the only data with analyst decisions.
16. **A working pipeline for the final analysis comes first** (owner, night of 14 Dec): built with subagents on
    the GPU machine, with ablations; it may be imperfect and must produce meaningful output. Kinds of claim,
    scoping by neighbouring clusters, reading texts in no cluster, confirmation by System 2, quotes, summaries
    and the `interpret` command (F33 to F38) were built under it and are open to change.

Proposed and not yet confirmed:

1. A cluster that fails its test goes to review and is not dropped (F8, F29).
2. Human coverage and blind preference are the headline for the sentence; the detection score is a diagnostic.
3. The target sample gets a locked test slice; infodemic is the only public dataset held out.
4. Sonnet 5.5 is the judge model; quotes stay in the original language with an English gloss.
5. Evidence sentences are scored by System 1, and System 2 confirms every drop (F4, F5, F15).
6. Background comes from Wikipedia and Wikidata first, by code; open web search is an experiment (F31).
7. A cluster is dropped by its count of on-topic texts once System 1 has read every member, and System 2 takes
   no part in placement by default. Built and measured on 14 Dec (section 7) and applied as the default; the
   owner was told and has not yet confirmed it. It replaces the second half of item 5.
8. A command that asks one closed question over a set of texts; the code exists and no command exposes it.
9. For a corpus in several languages topikit embeds with `BAAI/bge-m3` in place of Jina v5 (section 7); the
   choice is the owner's and the topikit owner's. Subtracting language means is an optional further step.
10. Before the large topics of a run are read, a shortlist picks the likely candidates for each text by embedding
    and System 1 confirms them; what the shortlist misses has to be measured first.

Still assumed:

1. "Interpretability agent" means block 3 of the design with search and a decision component added. It is not the
   analyst-facing agent of block 5.
2. The old pipeline is the baseline and the source of prompts, not a dependency.
3. Messages stay in their original language; outputs are English.
4. Results are parquet files; another service loads them into the warehouse.
5. topikit and the agent run on machines that share a filesystem.

## 11. Open questions

1. **Shape of the endpoint.** Jobs that take a manifest path (section 8), as proposed and as the review recommends.
   The alternative, one request per cluster with messages inline, leaves the agent without a message index. Confirm?
2. **People.** Decided on 13 Dec: labelling starts after the proof of concept. Still open: who reads Ukrainian and
   Russian and can label about 600 messages then and about 900 at the end, and who is the analyst for the 150
   clusters. A rough guess is half a minute per message, so about a working day for each message-level pass.
3. **Review capacity.** How many clusters can a person review per run? Abstention thresholds are set from it (F18).
4. **Stored runs.** Answered on 13 Dec (sections 3 and 10).
5. **Where System 1 runs.** The benchmarked open models are 9B to 31B parameters by their names, so a GPU node is
   the likely home: JUPITER or another machine? And may these texts go to a hosted decision model (the two that
   lead the benchmark are proprietary), or open weights only?
6. **Benchmark data.** May the datasets be copied to this machine (gitignored), and may their texts be sent to a
   hosted model? Two carry usage notes: UKElectionNarratives "do not publish", MultiClaimNet "restricted access".
   If not, those two run on a self-hosted model only or are left out.
7. **Budget.** The pilot is approved, under $25. Open: the cap for a full evaluation run, set from the pilot's
   numbers.
8. **Moldova.** Answered on 13 Dec: Ukraine first (section 10).

## 12. What the review changed

Finding ids are those of `docs/spec-review.md`.

| Finding | Change | Where |
|---|---|---|
| A1 revise loop broadens, stops unreliably, drops the cluster | Two numbers to pass; separate revise and confirm sets; sizes grow with the cluster; a failed test goes to review; a second claim is looked for | F1, F3, F8, F29 |
| A2 message-level calls exceed the cost and rate assumed | Verdicts in batches with an id check; effort and token cap per step; money cap instead of token cap; pilot first | N1, N2, N4, section 7 |
| A3 System 1 decides where embeddings are weakest | System 1 ranks, System 2 decides. Withdrawn on 13 Dec: the finding was about a classifier on the run's embeddings, which is not what System 1 means (section 13) | F15 to F17 |
| A4 copied quotes fail the verbatim check; reposts unspecified | Evidence by sentence number; evidence counted on distinct texts; `single_text` | F1, F5, F6 |
| A5 one status for three outcomes | Three outcome columns; review reasons; drops limited to three reasons | F8, F18, F22 |
| A6 file references do not match a topikit run; a job has no identity | Manifest; job key from content; fingerprints; path root; no pickle | Sections 3, 4, 8; F19, F20 |
| A7 merge chains and is never re-tested | Mutual coverage; all pairs must pass; re-test after merge; own budget | F12, F22 |
| A8 refusals fall on the most extreme content | `refused` apart from `failed`; second model; reported by topic; measured in the pilot | N6, section 7 |
| A9 model-requested search loosens the untrusted-text rule | Removed; code alone picks what is read | F23, F24 |
| A10 coarse category given as a prior | Counted by code and compared after the decision | F4 |
| A11 reach presented as a count | A rate among the nearest, stored as an estimate | F10, section 4 |
| B1 detection score is circular | Demoted to a diagnostic with reference sentences; human coverage and blind preference lead | Section 7 |
| B2 gold labels are subtopics; no locked target slice | Public labels for placement and evidence only; clusters with a known claim; locked slice; message-level human labels | Section 7 |
| B3 samples too small; intervals too narrow | Two-level bootstrap; label counts printed; SemEval development set not used for clusters; one public set held out | Section 7 |
| B4 judge agreement does not support the gates | Sensitivity and specificity per judge and language; corrected rates; one rubric | Section 7 |
| B5 gates conditional on what is kept | Every measure over all input clusters; kept-share gate; dropped clusters in the analyst's sample | Section 7 |
| B6 baseline not comparable | Written deviations; domain paragraph in both recipes; common fields only | Sections 3, 7; F27, F28 |
| B7 string checks across languages | Left to judges | Section 7 |
| B8 injection and robustness undefined | Attacker's goal as success; 300 trials; noise floor | Section 7 |
| B9 old reviews as a naming test | Placement labels and context only | Section 7 |
| Missing: no-actor rule unchecked | A requirement, a measure and a gate | F2, F30, section 7 |
| Missing: stance | `disputes` verdict in the one rubric | F3, section 7 |
| Cut or defer | Inline endpoint, text search, voting and the cascade deferred | F15, F17, F21, F23 |

Not taken from the review: its suggestion of a model with tools for diagnosing failed clusters is listed as a later
experiment only. The no-tools rule it runs against is now ours to change (section 13).

## 13. What the owner's review changed (13 Dec)

| Comment | Change | Where |
|---|---|---|
| The v2 pipeline selects messages by MMR; how does the agent select instead? | The baseline's input is corrected: the v2 pipeline passes the MMR pick, and "the 30 nearest" is only the fallback when the old code runs alone. The agent's reading set starts from the same pick and adds random members beyond the 50 nearest. What is new is what is held back: two random sets of members no naming call sees, and two sets from outside the cluster | Section 3; F1; section 7 |
| Previous runs exist and were verified for precision | They are the baseline on the target corpus, with their limits written down; the baseline recipe serves public data only | Sections 3, 4, 7; F27 |
| Why does the agent write to Postgres? | It does not. It writes parquet files; a loader owns the warehouse | Sections 2, 4, 8 |
| The design page can change in every aspect | Its rules become this project's defaults; proposed changes are listed | Sections 10, 14 |
| Can an LLM count sentences? | Nothing counts. System 1 scores each sentence; where an LLM selects, it copies labels that code printed | F5 |
| System 1 means a decision model; why an LLM for everything? | A decision model answers every closed question first; the LLM writes and takes the questions System 1 is unsure of. "System 1 ranks" is withdrawn | F3 to F5, F14 to F17, N2, N4, section 7 |
| Tools for context, such as the internet or a wiki | Background lookups in a fixed source, made by code; open web search as an experiment | F23, F24, F31, section 7 |

## 14. What this spec would change in the system design

The design page is not edited yet. These are the changes this spec implies for it:

1. **Block 3 is a service called with a manifest,** not a function over tables in memory.
2. **The decision component has two kinds of model:** a decision model for closed questions, an LLM for writing
   and for the questions the decision model is unsure of.
3. **A cluster ends with three outcomes and one status.** `needs_review` with reasons is a state of its own, and
   drops are limited to three reasons.
4. **The untrusted-text rule is restated.** Message text never chooses an action: a model that reads messages
   returns a fixed structure, and lookups are made by code from checked terms.
5. **Block 4 loads files.** The agent writes parquet and no database; nearest-message search starts in the agent's
   own process.
6. **Validation rests on people and stored runs:** message-level human labels on a locked slice, and the old
   pipeline's stored runs as the baseline.

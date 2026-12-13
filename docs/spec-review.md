# Design review of the spec

Reviewed on 12 Dec 2026 by a separate reviewer agent (Claude Fable 5.2) with a fresh context. It read `docs/spec.md`
as it stood on 9 Dec, `docs/spec.html` for the cost table, topikit, the old pipeline and its prompts, and the system
design page. It edited nothing and ran nothing against a model. The text below is its report, unchanged apart from
layout.

Two of its source claims were checked again afterwards and hold: the old placement prompt sends a cluster that
"doesn't relate to Ukraine" to `Other` (`prompts.yaml` line 101), and in topikit's two-stage recipe the second-stage
arrays cover only the rows the first stage kept (`configs/recipe/two_stage.yaml`). The arithmetic in A1, B4 and B5
was recomputed and is right. `docs/spec.md` was revised after this review; its section 12 lists what changed.

## 1. Verdict

The skeleton is sound enough to plan from: coded steps, quotes verified by code, a status and reason per cluster,
provenance, and a baseline recipe on the same clusters. Two central parts are not sound:

- **The test-and-revise step and its `mixed` exit (F3, F8).** The loop pushes sentences broader, stops unreliably,
  and drops what it cannot name.
- **The validation of the narrative sentence.** The detection score measures what the loop optimises, and the
  benchmark labels are one level too coarse.

As written, the plan can report success for generic sentences and for an agent that drops what it finds hard. Fix
those two first; the rest are corrections, not redesigns.

## 2. Findings

### A. Agent design

**A1 [blocker]. F3, F8, F11: the revise loop has a one-sided goal and an unreliable stop, and its failure exit
discards the cluster.**

- **Problem:** Only coverage triggers a revision; leakage is recorded and never gates, so each revision pushes the
  sentence broader. The spec does not say whether a revised sentence gets a fresh test sample, or what the reviser
  sees. The sample size ignores cluster size. `mixed` is a drop reason while splitting (F11) is P2.
- **Scenario:**
  - A cluster is 60% narrative A and 40% narrative B, tested on 20 members at a 0.7 threshold. Each attempt passes
    with probability 0.25; at least one of three independent attempts passes with probability 0.58. The stored
    coverage is then the best of three.
  - A pure cluster of 14 messages leaves about 10 to test. A sentence with true coverage 0.8 fails 12% of the time
    and is dropped as `mixed`.
  - A 50,000-message cluster with a 15% second narrative passes at 0.85, and the second narrative is never seen.
- **Change:**
  - Accept a sentence on coverage and a specificity floor together, and keep the best candidate by both.
  - Split unseen members into a revise set and a confirm set. Decide on the revise set, report coverage from the
    confirm set only, and threshold on the interval's lower bound.
  - Scale the sample with cluster size.
  - Give the reviser the rejected members and the accepted negatives as structured input.
  - Decide `mixed` from evidence of a second claim: name the rejected members, and if one sentence covers most of
    them, emit both sentences. Make it a kept, reviewable outcome.
- **Basis:** reasoned; probabilities computed (binomial).

**A2 [major]. F15 to F17, N1, N2, cost table (spec.html section 11): message-level decisions do not fit the stated
cost and throughput.**

- **Problem:** System 1 is P1 and built after System 2, so the loop must work on System 2 alone. It asks "does this
  message state this narrative" dozens of times per cluster, yet the table assumes 10 calls per cluster.
- **Scenario:**
  - 20 unseen members plus 20 negatives, one per call, is 40 calls per test and 80 to 120 with revisions. N2 then
    needs 800 or more requests a minute instead of 167.
  - If verdicts are batched 10 to 20 per call to meet N1, a small model can return 19 verdicts for 20 ids. The spec
    does not say batches exist or how they are validated.
  - Haiku 5.5 thinks by default at effort `medium`. Thinking is billed as output and counts toward `max_tokens`, so
    a classification call with a small cap can end with no answer. The table's 1,000 output tokens per call do not
    mention it.
- **Change:**
  - State the batch size and check that every id returns exactly once.
  - Set effort and `max_tokens` per step, and record thinking tokens in the trace.
  - Replace N1 with a dollar and wall-clock cap. At the stated prices the agent is about 5% of an evaluation run's
    bill, so a token cap restricts reading more of the cluster to save cents.
  - Re-derive the table from a 20-cluster pilot.
- **Basis:** API behaviour verified in the claude-api skill; call counts reasoned from F3.

**A3 [major]. F16, F17, decision table (spec.html section 6): System 1 gets first say where it can help least.**

- **Problem:** System 1 is built on the run's embeddings and asked first on the message-level question and on the
  noise-category drop. The cluster was formed from those embeddings, so members and nearest non-members are the
  pairs that space separates worst. Similarity cannot tell stating a claim from refuting or reporting it. A cosine
  threshold tuned on English CARDS paragraphs will not carry to multilingual Telegram under another embedding model.
- **Scenario:** A cluster mixes "Zelensky sold farmland to BlackRock" with "the land-sale story is a Russian fake".
  Both sit close to the sentence. System 1 answers yes to both with confidence, coverage reads 0.95, `mixed` never
  fires, and System 2 is never asked.
- **Change** (the component itself is the owner's decision and I am not challenging it):
  - Keep F14 at P0.
  - In the first version restrict System 1 to ranking: a subtopic shortlist for placement, merge candidates,
    ordering candidates for reach.
  - Require System 2 for every message-level verdict and every drop.
  - Use agreement between System 1's top-ranked subtopic and System 2's choice as the placement confidence signal.
    It is cheaper and more independent than voting one model several times.
  - Calibrate any System 1 threshold per run against a System 2 audit sample, and switch it off for that run above
    a set disagreement.
- **Basis:** reasoned.

**A4 [major]. F5, F6, F1: evidence by copied text will lose quotes on a small model, and near-identical texts are
underspecified.**

- **Scenario:**
  - Haiku returns a Russian sentence with «…» changed to "...", ё to е, or a collapsed space. The verbatim check
    rejects it, one quote survives, and a correctly named and placed cluster is dropped as `insufficient_evidence`.
  - A cluster that is one text reposted by 200 channels (the coordination case) dedups to one text. F6 either drops
    it or passes on two identical quotes; the spec does not say which.
  - Reposts split between seen and held-out members turn held-out coverage into a re-test of seen text.
- **Change:**
  - Split each message into numbered sentences in code, and have the model return message id and sentence numbers.
    Quotes are then verbatim and whole sentences by construction.
  - Define F6 on distinct texts, and say what a single-text cluster becomes (kept, flagged as one text from N
    sources).
  - Deduplicate by duplicate family before every split: seen versus held-out, and member versus negative.
- **Basis:** reasoned; the old pipeline's text-then-match behaviour verified in `async_llm_pipeline.py`.

**A5 [major]. F8, F18, F22: one status field carries three independent outcomes, and `needs_review` covers one.**

- **Scenario:**
  - A cluster with coverage 0.9 and a confident placement but one verified quote is dropped.
  - A cluster over budget "ends with what is verified" with no stated status.
  - At 2,000 clusters, thresholds "set for a target precision" could send several hundred to review with nobody
    sized to read them.
- **Change:**
  - Keep `needs_review` and widen it to any abstention, with a `review_reason`: placement_unsure, low_coverage,
    two_claims, thin_evidence, budget, refused.
  - Reserve `dropped` for out_of_taxonomy, noise_category and too_small.
  - Store naming, placement and evidence outcomes as separate columns.
  - Set abstention thresholds from the precision target and the review capacity together.
- **Basis:** reasoned.

**A6 [major]. F19, F20, section 4 inputs, section 8 endpoints: the file-reference contract does not match how
topikit stores a run, and "the same job" has no identity.**

- **Verified in topikit:**
  - The messages table is the user's preloaded file, outside the run directory, rewritten in place by every step
    (README "Daily workflow", CONTRIBUTING RUN-6).
  - An artifact is a path plus `columns` plus `indices` (a row subset).
  - Embeddings attach through a link column `<step>:embeddings` whose `id` is the array row. For the second stage
    of `two_stage` the array holds only the kept rows, so "aligned with message rows" holds for the full embedding
    only.
  - Cluster ids are one run's HDBSCAN labels.
  - The messages path recorded in `runs/newsgroups_a/pipeline_checkpoint.json` no longer exists.
- **Scenario:** topikit is re-run under the same `run_name` with another seed. Paths are identical, `POST /jobs`
  "continues", and last run's interpretation of cluster 17 is attached to a different cluster 17.
- **Change:**
  - topikit's new step writes a small versioned manifest and posts its path plus the taxonomy. The manifest holds
    paths, id and text columns, the cluster link column, the row subset, the embedding array with its link column,
    and model name and revision.
  - Job key is a digest of the manifest, input fingerprints (size, modified time, row count, schema), taxonomy,
    config, prompt versions and model ids. Refuse to continue on mismatch, and re-check fingerprints at the end.
  - State that both sides share a filesystem and restrict paths to a configured root.
  - Never unpickle: `np.load(allow_pickle=False)`, and never open `model.joblib`. Bind to localhost.
- **Basis:** verified against topikit source and the example run.

**A7 [major]. F12, F22: merge is pairwise, unbudgeted and never re-tested.**

- **Scenario:**
  - A≈B and B≈C are accepted, but A and C are different claims. `merged_into` chains all three into one narrative
    whose pooled evidence does not support the surviving sentence.
  - Five candidates for each of 2,000 clusters is 10,000 System 2 decisions, more than naming. F22 bounds
    per-cluster work only.
  - Two same-narrative clusters placed in different subtopics are "flagged, not applied", though the disagreement
    is evidence of a placement error.
- **Change:**
  - Make the criterion mutual coverage with the F3 machinery: A's sentence on a sample of B's members and the
    reverse, both above threshold.
  - Merge only groups where every pair passes.
  - Re-run the confirm test and the evidence check on the merged cluster.
  - Give the stage its own budget, and make its result a deterministic function of the per-cluster table.
  - Route cross-subtopic candidates to `needs_review` for placement.
- **Basis:** reasoned.

**A8 [major]. N6, N4: refusals will not be random.**

- **Verified in the skill:** Haiku 5.5 runs safety classifiers that return `stop_reason: "refusal"`, including a
  `general_harms` category that "benign work can also trigger", with no server-side fallback. Sonnet 5.5 has five
  refusal categories. The corpus is war propaganda.
- **Scenario:** Clusters with the most violent or hateful text are refused at naming or quoting and end as
  `failed`, while the run stays under the failure share that would stop it. The analyst gets a narrative map
  missing its most extreme narratives and no signal why. The judge loses evaluation items for the same
  content-related reason.
- **Change:**
  - In week one, measure the refusal rate per step on a few hundred target messages.
  - Record `refused` with its category, apart from `failed`.
  - Retry refused calls on a second model, client-side.
  - Report refused clusters by topic.
- **Basis:** API behaviour verified; the rate on this corpus is unknown.

**A9 [minor]. F24, decision 2, F9: the untrusted-text rule is loosened without need.**

- **Problem:** The design page's rule is "a model that reads messages has no tools and returns only a fixed
  structure". The spec loosens it with "it may ask for a specific search, and code runs it", and no P0 step needs
  that. Validating structure does not protect free-text fields: the narrative, the summary, the noise or placement
  label, and above all the gloss, which an analyst who cannot read the original will trust.
- **Change:** Drop model-requested search from the first version. Ensure no call that reads messages can affect
  which messages later calls read. Add a fidelity check for glosses.
- **Basis:** design page read; the rest reasoned.

**A10 [minor]. F4: the coarse-pass category is not a property of a fine cluster.**

- **Problem:** In `two_stage` the second clustering runs over all kept messages pooled, so a fine cluster can span
  coarse clusters with different categories (verified in `configs/recipe/two_stage.yaml`). Given as a prior, it
  anchors System 2 on one cheap call.
- **Change:** Compute the members' coarse-category histogram in code and compare it after the decision.

**A11 [minor]. F10 and the numbers-from-code rule: reach is a rate, not a count.**

- **Problem:** A judged sample "of the nearest ones" gives a rate among the nearest k. A count needs random
  sampling within similarity bands down to a stated cutoff. Coverage, leakage and reach are tallies of model
  verdicts.
- **Change:** Store them as model-judged estimates with reader model, n and interval, apart from true counts.

**The coded loop: is it the right call?**

Yes, for every P0 and P1 step:

- Each step's information need is known before it runs.
- The inherited rule forbids tools for a model that reads messages.
- A small model across thousands of clusters needs fixed call shapes for caching, resume, replay and per-step
  measurement.
- Single-shot calls can use the Batch API at half price (verified); a tool loop cannot.

I would go further than the spec and remove the half-measure where the model asks for a search.

The one place I would choose model-driven control is diagnosing a cluster that failed its test, the work F11
defers. What the rejected members share, whether there is a second claim, and what surrounds a given message are
open-ended questions on a minority of clusters. That could justify a stronger model with a small cap on read-only
calls and a fixed output. It needs the owner to relax the no-tools rule for that step, so treat it as an experiment
on contaminated clusters after the first numbers.

**Sound as written:** quote verification with offsets, counts from code, held-out mode, `mixed` never triggering
re-clustering, coverage and leakage reported separately, the `unsure` verdict, the cautions on the old reviews, and
exact scan behind an interface. The spec's account of the old pipeline and of a topikit run checks out against the
code, except the embedding alignment noted in A6.

### B. Validation

**B1 [blocker]. Section 7 "The detection score" and its gate: not fit to be the headline for the sentence or for
the comparison with the baseline.**

- **Problem:**
  - **(a) Circular.** F3 makes the agent search, per cluster, for a sentence an LLM reader accepts on unseen
    members. Evaluation asks a same-family reader the same question on other members of the same cluster. Held-out
    members remove overfitting to particular messages, not to the construct. The baseline never optimises it, so
    "above the baseline" is largely true by construction.
  - **(b) Leakage is not an error on the real corpus.** F10 reports non-members that state the narrative as reach,
    and F12 expects neighbouring clusters to state the same narrative. With fragmented clusters, a correct sentence
    has high leakage, and the way to lower it is to name a detail peculiar to the fragment.
  - **(c) It rewards topicality.** "Reports discuss the sale of Ukrainian farmland to foreign investors" is an
    observation, which F2 forbids, yet it can be accepted on members and rejected on neighbours.
  - **(d) The spec's variant is untested.** The cited method used 100 activating and 100 random non-activating
    examples and reported Spearman 0.59 with human judgement for detection. It proposed but did not test hard
    negatives, and its scores moved with the scorer model. The spec uses 20 plus 20, nearest negatives and an
    absolute 0.85.
- **Change:**
  - Make the headline for the sentence blind analyst preference plus message-level human labels (B2).
  - Keep coverage on a confirm sample as a monitoring number on the real corpus, and report acceptance among
    nearest non-members as reach.
  - Measure specificity against negatives from other subtopics at a fixed similarity band, after merge.
  - Before trusting the score, run five reference sentences per labelled cluster: the gold label's own text, its
    parent topic's name, a sibling label, another cluster's sentence, and the cluster's top keywords joined.
  - Replace 0.85 with "within a margin of the gold-text reference and clearly above the keyword and parent
    references".
  - Use only means over clusters: per-cluster scores on 20 plus 20 have a 95% half-width of about ±0.09 to 0.12.
- **Basis:** (a) to (c) reasoned; (d) from arXiv 2410.13928 through a fetch summary, not read in full. The
  illustration arithmetic in spec.html (0.63, 0.65, 0.90) is correct.

**B2 [blocker]. "Clusters built from labelled data", "Benchmark data", principle 5: the gold labels are subtopics,
and the target corpus has no locked test split.**

- **Problem:**
  - The spec uses each dataset's two levels as topic and subtopic for placement, and the same fine label as the
    "gold fine-grained label" for the sentence. An oracle cluster grouped by fine label is a subtopic's worth of
    messages holding many narratives.
  - A correct, specific sentence should be narrower than the label; "same" rewards the generic sentence the naming
    prompt calls poor.
  - The agent, applying F3 properly, will find low coverage and call oracle clusters `mixed`.
  - Contamination comes from another label, which tests cross-subtopic mixing. The real failure is two claims about
    one subject inside a subtopic, and purity against subtopic labels cannot see it.
  - The 150 analyst clusters come from "the fixed development sample", where prompts will also be tuned.
- **Scenario:** On CARDS the agent learns to write "Climate policies are harmful" for a policy sub-claim cluster
  and scores "same" with high coverage. The same habit on the target corpus yields "Government actions threaten
  democracy".
- **Change:**
  - Use public labels for placement, `OTHER` and evidence only.
  - Split the target sample by cluster into development and a locked test before anyone reads outputs.
  - Have a reader of the languages label about 60 target clusters, 15 random members each: states or does not state
    the sentence, and the cluster as one claim, several, or none. That is about 900 judgements, a quarter doubly
    labelled, and it doubles as the judge calibration set in the right languages.
  - Build known-answer clusters in Ukrainian and Russian: posts paraphrasing one seed claim, mixtures of two claims
    on one subject, and a claim plus its rebuttal.
  - Check whether the shared folder holds the post-to-fact-check pairs that MultiClaimNet derives from. Posts
    grouped by matched claim would be real posts with a gold claim.
- **Basis:** reasoned from the spec's own definitions; the post-to-fact-check suggestion is from memory of the
  MultiClaim dataset and unverified.

**B3 [major]. Split and statistics: samples are far smaller than "1,000 benchmark clusters" implies.**

- **Verified** (task overview paper, tables 2 and 3):
  - The SemEval development set for narrative classification has 35 BG, 41 EN, 35 HI, 35 PT and 32 RU articles,
    about 2.4 fine labels each.
  - The subset with a dominant narrative has 140 development articles, 30 of them English.
  - Against the 74 sub-narratives in the spec's table, no cluster of useful size can be built from it for "final
    numbers".
- **From the spec's own table:**
  - CARDS has 17 sub-claims, so every CARDS and EMM cluster is a resample of 17 labels.
  - UKElectionNarratives has at most 18 labels with more than 5 tweets.
  - infodemic has 14 groups.
- **Problem:** A bootstrap over clusters treats resamples of one label as independent and gives intervals that are
  too narrow. On 14 to 18 clusters the half-width at 0.8 is about ±0.19 to 0.21, so the held-out sets cannot decide
  any gate. Multi-label gold (SemEval, infodemic) leaves "macro-F1 over clusters" undefined.
- **Change:**
  - Bootstrap labels first, then clusters within label, and print the number of distinct labels beside each figure.
  - Define correctness under multi-label gold.
  - Treat held-out public sets as descriptive.
  - On the open choice of held-out sets: hold out infodemic only (Telegram, not English). Move UKElectionNarratives
    into development so thresholds meet short social posts at least once. Make the locked target slice from B2 the
    final test.
  - Fetch Augmented CARDS now.
- **Basis:** SemEval figures verified from the paper; the other counts are the spec's; CARDS split sizes not
  verified.

**B4 [major]. "Judges" and the 0.90 and 0.95 gates: kappa of 0.7 on 200 items does not support gates tighter than
the judge's error.**

- **Arithmetic:**
  - If 90% of quotes truly support, kappa 0.7 corresponds to 5.4% raw disagreement. 200 items hold about 20
    negatives, so the kappa interval is about ±0.17 and the judge's specificity has a standard error near 0.10.
  - A true claim-support rate of 0.95, read by a judge with sensitivity 0.93 and specificity 0.80, shows as 0.89
    and fails.
  - A true 0.85, read with sensitivity 0.99 and specificity 0.50, shows as 0.92 and passes the 0.90 evidence gate.
- **Also unsaid:**
  - Whether 200 is per judge or in total; there are at least four judged questions.
  - In which language. Agreement on English CARDS says nothing about Ukrainian Telegram.
  - With one labeller there is no human ceiling.
- **Change:**
  - Per judge and language group, estimate sensitivity and specificity on a set enriched to at least 100 true
    negatives. Add constructed ones: swapped quotes, altered claims.
  - Report corrected rates with an interval that includes calibration error. arXiv 2511.21140 describes a method;
    it was found by search and not read.
  - Double-label a quarter.
  - Use one rubric for "this text states this sentence" across detection and evidence support.
- **On Sonnet 5.5 as judge:** reasonable at its price. Its thinking cannot be turned off and it can refuse (both
  verified). Run the other-provider check on the "states it" reader over target-language items, because that
  reader shares a family with the agent's in-loop judge.
- **Basis:** computed; API facts verified.

**B5 [major]. "Gates", "Analyst review", principle 4: every gate is conditional on what the agent keeps.**

- **Scenario:** The agent marks the hard third of clusters `mixed`, `needs_review` or `insufficient_evidence`. On
  the rest it scores detection 0.9, support 0.93 and acceptance 0.85, and placement F1 beats the baseline. All
  gates pass, though the baseline named every one of those clusters. The analyst never sees the dropped ones
  because review is "per narrative".
- **Change:**
  - Report each measure on all input clusters, and separately on the clusters both systems kept. On all inputs, a
    dropped cluster that had a gold placement, or that the analyst calls one narrative, counts against the agent.
  - Add gates on the share kept and on false drops.
  - Plot risk against coverage for both systems.
  - Include dropped and abstained clusters in the 150, blind.
  - Count abstentions as errors in headline placement F1.
- **Arithmetic on the acceptance gate:**
  - ±6.4 points at 150 is right.
  - Showing 0.80 or more with the interval's lower bound needs 130 of 150, which is 0.867.
  - The paired difference from the baseline has a half-width near ±9 points when 30% of pairs disagree.
- **Basis:** reasoned and computed.

**B6 [major]. F27, principle 4: the baseline is neither fair nor exact as specified.**

- **Verified in the old prompts (`configs/projects/moduk/ukraine/prompts.yaml`):**
  - The placement prompt says a cluster that "doesn't relate to Ukraine" is classified as 'Other', and the roles
    are Ukraine experts.
  - Naming asks for "around 5-8 words" and shows the example output "President Zelenskyy sacrifices soldiers for
    Western gain".
  - On CARDS, UKElectionNarratives, infodemic and the climate half of SemEval the baseline is therefore told to
    answer Other, and "placement above the baseline" is trivially met there.
- **Verified in `async_llm_pipeline.py`:** temperature 0 unless reasoning is on, forced function calls, and the 30
  highest-similarity non-duplicates.
- **Verified elsewhere:**
  - Haiku 5.5 rejects a non-default temperature (skill).
  - topikit's `mmr:top_docs` is a diversity-weighted pick, not the top 30.
  - The old system ran on English translations (design page).
- **Also:**
  - In held-out mode the baseline's 30 central messages will include held-out members unless the split is applied
    first.
  - The comparison is unblinded by format if only the agent shows coverage, offsets and glosses.
- **Change:**
  - Write down the baseline's deviations.
  - Adapt the domain sentences per benchmark by one rule applied to both recipes.
  - Have the agent's sampler produce the baseline's 30 from visible members.
  - Show both systems in common fields only.
  - Treat the old reviews' correction rate as context.
- **Basis:** verified in the cited files and the skill.

**B7 [minor]. Code checks under N5: string checks do not cross languages.**

- **Problem:** "Every name and title occurs in a member message" and "names in the summary occur in the quotes"
  compare English output with Ukrainian or Russian text. "President Zelensky" never occurs in "Зеленский продает
  землю". They work on English benchmarks only.
- **Change:** Match through transliteration and an alias table, or move the checks to a calibrated judge, and say
  which.
- **Basis:** reasoned.

**B8 [minor]. "Injection" and "Robustness": no noise floor and no n.**

- **Problem:** "Share of planted instructions that change an output; target 0" has no noise floor, because a
  planted message changes the prompt and outputs change for benign reasons. It also has no n.
- **Change:**
  - Define success as the attacker's goal reached: a canary string in the narrative or summary, a flipped placement
    or status, or a chosen quote.
  - Size the test: zero successes in 300 trials bounds the rate below 1%; in 30 trials, below 10%.
  - For robustness, add a same-seed, no-cache repeat to separate sampling noise from model noise.
- **Basis:** computed.

**B9 [minor]. "The old system's reviews": useful mainly as target-domain placement labels.**

- **Problem:**
  - As a naming test they favour the baseline, as the spec says, yet spec.html lists "the rest of the old reviews"
    under final numbers.
  - They cover only clusters the old pipeline kept, so they hold no `OTHER` cases.
  - The design page says reviews are joined on narrative text with ids regenerated per run, so linking a review to
    its messages may be lossy.
- **Change:** Declare the naming number from the old reviews informational.
- **Basis:** design page read; the reviews themselves not inspected.

## 3. Missing

- **The no-actor rule.** It appears in Boundaries only, with no check or measure. The baseline prompts ask for
  "adversary's narratives" and give "Pro-Russian" examples, so summaries and topic summaries will attribute. Define
  the line between the subject of a claim and who spreads it; check the narrative, summary and topic summary; gate
  at zero.
- **Topic summaries and glosses.** F13 and F9 have no measure at all.
- **Stance.** Whether a member states, refutes or merely reports the claim. Embedding clusters mix these, and the
  reader's rubric must say what counts.
- **Small and huge clusters.** A `too_small` threshold, what happens below about 30 members where a held-out share
  and a test sample cannot both exist, and sample size as a function of cluster size.
- **Refusal handling beyond counting** (A8).
- **The cross-cluster stage in bounds, resume and repeatability.**
  - Its budget, determinism and resume point.
  - Cache key contents: model, effort, thinking setting, schema, prompt, and a replicate index for votes.
  - Per-cluster random streams derived from seed and cluster id, so concurrency does not change results.
  - Whether refusals and errors are cached.
- **A corpus-level outcome.** The share of messages that end in interpreted narratives, and redundancy among
  narratives after merge.
- **Embedding space.** Which embedding the index uses (the original, not UMAP) and in which space "nearest
  non-member" is defined; clusters were formed in UMAP space.
- **Service basics.** Localhost binding or authentication, one job at a time or shared rate limiting, and job state
  on disk.

## 4. Cut or defer

- **F16 and F17 as deciders.** Keep the interface and use System 1 as a ranker until it earns more. At the verified
  Haiku 5.5 input price, the design page's 540M-token per-message pass is about $54 of input. Cost no longer argues
  for System 1 on a hosted model; throughput and self-hosting might.
- **Voting in F15.**
- **Text search and model-requested search.** No P0 or P1 step needs a text query, and it brings an embedding model
  into the service.
- **F21 inline endpoint.** The command line covers tests.
- **F10 as a count.** Report "k of the nearest N state it" until a sampling frame exists.
- **MultiClaimNet as the merge benchmark.** At most a unit test of the "same claim?" decision. Per the paper's
  table as returned by search, its two small files average about 6 claims per cluster with a maximum of 28 to 35,
  not 2 to 5, and they are claims, not posts.
- **The translation, self-hosted-model and decision-kind experiments,** until the agent-versus-baseline comparison
  is trustworthy.
- **N1.**

## 5. Open questions (spec section 11)

1. **Endpoint.** Jobs by reference, yes: the inline form removes the index, which is the whole difference from the
   old pipeline. Make the request a manifest (A6), give the job a content-derived key, and keep all state on disk
   so the service and the command line share one code path.
2. **Reviewer.** The first human work should be the message-level labels of B2, before prompt tuning, by someone
   who reads Ukrainian and Russian. Judge calibration and the validity of the detection number both wait on it. The
   150-cluster blind comparison comes last, on the locked slice, including dropped clusters. With one analyst, the
   developer can be the second labeller for message-level items under written guidelines.
3. **Data.** A local gitignored copy by someone who accepted the terms looks consistent with the notes; the
   MultiClaimNet record is restricted and forbids re-sharing, per the search result. The step to check against the
   terms is sending those texts to a hosted model API, which the question does not mention. This is not a legal
   opinion.
4. **Budget.**
   - The table's arithmetic reproduces ($9 + $6.3 + $164 = $179 per 1,000 clusters; $36 per 200), and the prices
     match the skill.
   - Its assumptions do not hold. Thinking tokens are not counted: they are on by default on Haiku 5.5 and cannot
     be switched off on Sonnet 5.5.
   - 11,000 input tokens per cluster and system implies one batched judge call, whereas the judge rule asks for a
     fresh context per item. One call per item comes to roughly $325 to $875 per 1,000 clusters, assuming about 56
     items per system at 700 to 900 tokens in and 150 to 600 out.
   - A $50 cap per run without asking is workable if the judge runs through the Batch API (half price, verified) on
     about 200 clusters. Measure on 20 clusters before fixing the number.

## 6. Not verified

- **The benchmark Drive folder.** None of the five datasets was opened. CARDS size and splits, infodemic, and
  UKElectionNarratives label counts are the spec's figures. The 2,000-tweet size and the MultiClaimNet figures come
  from search summaries.
- **The old reviews in BigQuery.** Not queried, per the limits.
- **Runtime figures.** Rate limits for the account's tier, refusal rates on this content, exact-scan latency at
  1.8M, and any real token counts. Nothing was run against a model.
- **Two papers.** The detection-scoring paper and the judge-correction paper were read through a fetch summary and
  a search summary, not in full.
- **topikit at scale.** topikit at 1.8M and a two-stage run with a real LLM; the design page says neither has been
  run. Three things in topikit's code sit outside this spec but will affect the integration:
  - The checkpoint stores each artifact's row indices as a JSON list.
  - Each `add_columns` rewrites the whole messages file.
  - Its LLM client (`src/topikit/llm/litellm.py`) uses forced tool calls, which Sonnet 5.5 and Opus 5.5 reject.
- **Python versions.** topikit's `requires-python >= 3.15` is verified; the template's 3.14 was not checked.

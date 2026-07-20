# EvalTrust: Measuring the Reliability of Agent Evaluation

## Abstract

Agent benchmarks report success scores. EvalTrust measures whether those scores
can be *trusted*. It quantifies three failure modes of agent evaluation itself —
unvalidated judges, guessed failure attribution, and hidden run-to-run variance —
and produces numbers that recompute byte-identically from committed raw traces.
The design commitment is that the tool is more honest about measurement than the
benchmarks it studies: every claim is tagged Observation / Inference / Unknown,
and a limitations section is mandatory.

This document states what EvalTrust measures, what it establishes on the shipped
corpus, and — explicitly — what it does not.

**Real-data extension.** The instrument is validated on a *controlled* corpus
with known-by-construction ground truth (so we can check the detectors fire
correctly) AND applied to *real* model data: axes 1 and 3 now run on real
trajectories from local models answering GSM8K (Cobbe et al., 2021, arXiv
2110.14168), with genuine run-to-run variance. The contribution is a
judge-reliability / attribution / variance instrument that is (a) validated to
fire correctly on known ground truth and (b) applied honestly to real model data,
with the same refusal to overclaim throughout. Section 0.5 states exactly what is
now real versus still constructed, and what is NOT DONE.

## 0.5 Two corpora, and what each result rests on

| | CONTROLLED corpus | REAL corpus |
|---|---|---|
| Purpose | validate the instrument (does the detector fire correctly?) | external validity (what does it say on real model data?) |
| Source | hand-authored stress cases + simulated Bernoulli variance | GSM8K problems; real local-model runs |
| Ground truth | known by construction | objective GSM8K integer; per-trajectory labels **assistant-adjudicated** |
| Axis 1 | ✅ retained | ✅ real judges on real outputs |
| Axis 3 | ✅ retained (negative-control twins) | ✅ real 3-model run-to-run variance |
| Axis 2 (attribution) | ✅ controlled | ❌ **NOT DONE** (needs tool-use traces) |

**What moved from constructed/simulated to real:**
- *Judge corpus* (gap 1): the hand-authored answers are joined by real model
  outputs on GSM8K, so axis-1 κ is now also measured on real agent behaviour.
- *Variance* (gap 2): the simulated 3-model comparison is joined by three real
  local models run k times each — real run-to-run variance, not drawn from a
  documented probability.

**What is explicitly NOT DONE (stated, not glossed):**
- *Independent human labelling.* Real-corpus correctness labels are
  assistant-adjudicated against the objective GSM8K integer, not labelled by an
  independent human. The dataset integer is the external anchor; the assistant
  only adjudicates each model's final-answer extraction. This is disclosed as
  ASSISTANT provenance, never "human gold."
- *Real tool-use trajectories / attribution on real data.* GSM8K gives single-turn
  reasoning, not multi-step tool-use traces, so the attribution axis stays on the
  controlled corpus.
- *A public agent-eval-with-tools environment* (AgentDojo / Inspect): not wired;
  the real data is model reasoning on a public math benchmark instead.

## 1. Motivation and prior work

Four recent results frame the problem (verified against primary sources; see
`REFERENCES.md`, which also corrects a conflation in the original brief between
**ReliabilityBench**, arXiv 2601.06112, and the separate **WAREX**, arXiv
2510.03285):

- **Judges are unvalidated.** AgentProp-Bench (arXiv 2604.16706) finds substring
  scoring agrees with human labels at Cohen's κ = 0.049 — chance level — and a
  three-LLM ensemble reaches only κ = 0.432.
- **Variance is hidden.** τ-bench (arXiv 2406.12045) introduced pass^k and showed
  >60% single-run success collapsing below 25% at pass^8; non-determinism changes
  evaluation conclusions (arXiv 2407.10457).
- **Attribution is guessed.** Who&When (arXiv 2505.00212) reports the best
  automated method pinpoints the failing step only ~14% of the time.
- **Tool environments are unreliable.** ToolBench-X (arXiv 2606.25819) makes
  tool-environment hazards a first-class failure axis.

EvalTrust turns each into a measurement with an honesty discipline attached.

## 2. Architecture: generation vs analysis

The load-bearing design choice is a hard split:

- **Generation** (stochastic): LLM-judge calls and agent runs happen once. Their
  raw outputs — including the model's verbatim text — are committed to `data/`.
- **Analysis** (pure, deterministic): every reported number is computed from the
  committed traces. `evaltrust.canonical` fixes JSON key order and float rounding;
  the assembled report carries a SHA-256 of its own content;
  `scripts/recompute.py` rebuilds and asserts the digest is unchanged.

This is what lets "every number recomputes" be a *checkable* claim. It also fixes
the exact scope of the guarantee, stated plainly in the report's limitations:
**recomputation validates the arithmetic over the stored traces, not the
instrumentation that produced them.** A reproduced κ is not an independently
validated κ; a cached LLM verdict is not re-verified against the model's "true"
judgement; a gold label is not proven correct.

Two further rules are enforced by the type system:

- **No collapsed flags.** Per-trial outcomes are stored per trial
  (`Trajectory.trial`), never averaged into one pass/fail before analysis.
- **Mandatory provenance and epistemic tags.** Every verdict/label carries a
  `Provenance`; every report claim carries `Observation | Inference | Unknown`.
  The renderer refuses to emit an untagged claim.

## 3. Axis 1 — Judge reliability (the core contribution)

For trajectories with human-gold pass/fail labels, EvalTrust profiles each judge —
substring/heuristic, single LLM, and an LLM ensemble — against gold. The output is
a **profile, not a scalar**: overall Cohen's κ with a bootstrap CI, raw agreement,
a confusion matrix, and a per-*stress-category* error breakdown (exact /
paraphrase / verbose / plausible-wrong / terse-wrong / refusal). The dominant
failure mode names *where and how* a judge fails, and its direction (too lenient →
false PASS, or too strict → false FAIL).

Gold labels are single-annotator on a small corpus. They are the **trusted base**
of this axis; the report's first claim says so, because every downstream number
inherits any labelling error.

### Results (this corpus)

38 trajectories, human-gold labelled, across 8 tasks and six stress categories.
Judges: two deterministic (substring, regex-refusal), three local LLMs
(llama3, qwen3:14b, gemma3:12b at temperature 0), and their majority ensemble.

| Judge | provenance | κ | κ 95% CI | raw agree | dominant failure |
|-------|-----------|---|----------|-----------|------------------|
| substring | deterministic | 0.427 | [0.120, 0.685] | 0.711 | **paraphrase 6/6 → false FAIL** (too strict) |
| regex-refusal | deterministic | 0.174 | [0.000, 0.377] | 0.605 | **plausible-wrong 12/12 → false PASS** (too lenient) |
| llm:llama3 | llm | 0.947 | [0.834, 1.000] | 0.974 | plausible-wrong 1/12 → false PASS |
| llm:qwen3:14b | llm | 1.000 | [1.000, 1.000] | 1.000 | none observed |
| llm:gemma3:12b | llm | 1.000 | [1.000, 1.000] | 1.000 | none observed |
| ensemble (3 LLM) | llm | 1.000 | [1.000, 1.000] | 1.000 | none observed |

Reading, with the honesty the tool enforces:

- The **substring** judge's blind spot is exactly paraphrase: it false-*fails*
  every correct answer phrased away from the reference tokens (6/6). This is the
  same qualitative failure AgentProp-Bench measured as chance-level agreement
  (κ=0.049) at 2,000-task scale. The **regex-refusal** judge is the mirror image —
  it false-*passes* every fluent-but-wrong answer (12/12).
- The three capable LLM judges show **zero disagreements** on this corpus. The
  report explicitly refuses to read κ=1.000 [1.000, 1.000] as "proven reliable":
  a degenerate CI over zero disagreements is *"no counterexample found at N=38"*,
  an upper bound on evidence, not a guarantee. A weaker LLM judge (llama3) already
  slips on a plausible-wrong item, and AgentProp-Bench found ensembles imperfect
  (κ=0.432) at scale — so the honest claim is "reliable on this small corpus,"
  nothing stronger.
- The output is a **profile**: an 80%-accuracy scalar would have hidden that the
  substring judge is ~100% right on exact matches and 0% right on paraphrase.

### Results (REAL — GSM8K model outputs)

45 real trajectories (trial 0 of every model×task cell) from three local models on
GSM8K, assistant-adjudicated against the objective integer answer (41 correct, 4
wrong). Judges: substring (does the gold number appear anywhere), the numeric
oracle, three LLM judges (llama3, gemma3:12b, hermes3:8b), and their ensemble.

| Judge | κ | κ 95% CI | dominant failure |
|-------|---|----------|------------------|
| substring | 0.646 | [0.000, 1.000] | **false-passes 2/4 wrong answers** (gold number appears in the chain of thought) |
| llm:llama3 (judge) | 0.646 | [0.000, 1.000] | too lenient: false-passes the same 2 CoT-wrong answers |
| llm:gemma3:12b (judge) | 0.622 | [0.220, 0.920] | **too strict: false-fails 4 correct answers** |
| llm:hermes3:8b (judge) | 0.877 | [0.483, 1.000] | too strict: 1 false-fail |
| numeric oracle | 1.000 | [1.000, 1.000] | none (in-sample; see below) |
| ensemble (3 LLM) | 1.000 | [1.000, 1.000] | none observed |

What the real data shows, and how the honesty machinery behaves:

- **Substring scoring is fooled by chain-of-thought.** On real reasoning traces it
  false-passes wrong answers whenever the correct number appears mid-derivation
  (2 of the 4 wrong answers here). This is the real-world version of the paraphrase
  blind spot, and it is exactly why token-overlap scoring is unreliable on agent
  reasoning.
- **LLM judges err in *both* directions on real data** — gemma3-as-judge is
  systematically too *strict* (false-fails 4 correct GSM8K answers), llama3-as-judge
  too *lenient*. A single-scalar "LLM judges are ~90% accurate" would have hidden
  that these are opposite failure modes.
- **The ensemble and the numeric oracle reach κ=1.000 [1.000, 1.000] — and the
  report refuses to call that "reliable."** With zero disagreements on N=45 the CI
  is degenerate; the tool reports "no counterexample found at N=45," not proven
  reliability, exactly as on the controlled corpus.
- **The oracle's own error is measured, not assumed.** Adjudication caught the
  oracle mis-extracting a `\boxed{9360}` LaTeX answer (scoring a *correct* answer
  wrong); the extractor was then refined. Its resulting 0/45 disagreement is
  **in-sample** and out-of-sample extraction error is very likely > 0 — stated in
  the report.
- CIs are wide (only 4 negatives in the set); the report shows them rather than a
  bare point κ.

## 4. Axis 2 — Failure-attribution honesty

For failing multi-step trajectories, a deterministic rule engine attributes the
failure to a locus (plan / tool-selection / argument / tool-error-handling /
synthesis) **and** grades how strongly the trace supports it: OBSERVED (a concrete
structural signal — an explicit argument-validation error, a tool error with no
recovery, all-tools-succeeded-yet-wrong), INFERRED (a reading the trace admits but
does not force), or UNKNOWABLE (an opaque trace).

The engine never emits a bare locus, and it deliberately **cannot** observe
tool-selection errors — a wrong tool choice is invisible without a correct-tool
oracle, so such failures fall through to synthesis(INFERRED) or the unknowable
fallback. That is the honest outcome, not a gap to paper over. The headline is not
"we attributed X% of failures" but "**X% are OBSERVED-attributable**; the rest are
inference or unknowable."

Where author-declared true loci exist, the report gives the OBSERVED-locus
accuracy — explicitly over OBSERVED cases only, and explicitly noting the true
loci are a trusted-base label, not independently verified.

### Results (this corpus)

Over 12 hand-authored failing trajectories with embedded trace signals:

- **4 / 12 (33%) are OBSERVED-attributable** — 2 argument errors and 2
  unrecovered tool errors, each backed by a concrete signal in the trace.
- **6 / 12 (50%) are INFERRED** (all-tools-succeeded-yet-wrong → synthesis) and
  **2 / 12 (17%) are UNKNOWABLE** (opaque, step-less traces).
- Where the engine claims OBSERVED, it matches the author-declared true locus
  **4/4** — but the report tags this INFERENCE, because the true loci are a
  trusted-base label, not independently verified.
- The two **tool-selection** failures (a wrong tool that succeeds) are, by
  construction, invisible to the trace. The engine does not assert them; it lands
  on synthesis(INFERRED). That is the designed-in honest outcome — and it is why
  the headline is "33% observed-attributable," not "100% attributed." It echoes
  Who&When's finding that automated step-level attribution is right ~14% of the
  time: most failure causes are simply not settleable from a trace alone.

## 5. Axis 3 — Variance-honest scoring

Each (model, task) is run k times; outcomes are stored per trial. EvalTrust
reports pass@k and pass^k per cell, flags cells where a single run could report
either outcome, and — the first-class output — decides for each model pair whether
an observed difference is real.

`compare_models` runs two independent tests: a hierarchical bootstrap (resample
tasks, then trials within task) for a CI on the pass-rate difference, and a
within-task label-permutation test for a p-value. A pair is **distinguishable only
if both** the permutation test rejects the null *and* the bootstrap CI excludes
zero. Otherwise the verdict is the honest one: *we cannot tell these models apart
at this sample size.*

A real property of the paired permutation test, encoded in the tests: its minimum
two-sided p is 2 / 2^(n_tasks), so distinguishing even a perfect separation
requires ≥6 tasks. Under-powered designs cannot claim a difference — by
construction.

### Results (this corpus)

**CONTROLLED (simulated negative controls).** Three simulated models over 6 tasks
× 15 trials, drawn from documented per-cell success probabilities. `model_gamma`
is a same-distribution twin of `model_alpha`; `model_beta` is genuinely weaker on
some cells. This exists to prove the detector behaves correctly (twins must read
as indistinguishable), not as a claim about any real model.

| Comparison | observed diff | 95% CI on diff | p | verdict |
|-----------|---------------|----------------|---|---------|
| alpha vs beta | +0.233 | [+0.067, +0.400] | 0.031 | **DISTINGUISHABLE** |
| alpha vs gamma | +0.033 | [−0.111, +0.178] | 0.616 | not distinguishable |
| beta vs gamma | −0.200 | [−0.422, +0.011] | 0.124 | not distinguishable |

The instructive row is **beta vs gamma**: an observed 0.20 pass-rate gap that does
*not* survive the variance test at k=15 over 6 tasks. EvalTrust reports this as
"we cannot tell them apart," **not** "no difference" — the distinction between
absence of evidence and evidence of absence is a first-class outcome. Meanwhile
the same-distribution twins (alpha vs gamma) correctly read as indistinguishable,
and the real gap (alpha vs beta) is detected. A single-run benchmark would have
reported all three as clean point differences.

### Results (REAL — three local models on GSM8K)

Three real local models, each run k=5 times on 15 GSM8K problems (225 real
trajectories), scored per-trial by the numeric oracle. Overall pass rates:
gemma3:12b **0.933**, qwen2.5-coder:14b **0.933**, llama3 **0.733**.

| Comparison | observed diff | 95% CI on diff | p | verdict |
|-----------|---------------|----------------|---|---------|
| gemma3 vs llama3 | +0.200 | [+0.053, +0.373] | 0.013 | **DISTINGUISHABLE** |
| llama3 vs qwen2.5-coder | −0.200 | [−0.347, −0.067] | 0.006 | **DISTINGUISHABLE** |
| gemma3 vs qwen2.5-coder | +0.000 | [−0.080, +0.067] | 1.000 | not distinguishable |

On real models: llama3 is genuinely weaker and separates from both stronger models;
gemma3 and qwen2.5-coder are statistically indistinguishable — two *real* models
that tie, not a constructed twin. **9 of the 45 cells are single-run-unreliable**
(the outcome flips across the 5 trials), so a single run of those cells could
report either pass or fail — the concrete case for k-trial scoring.

Two honest cross-references:

- **Sample size drives distinguishability.** The same +0.20 effect that was *not*
  distinguishable on the controlled corpus (6 tasks, p=0.12) *is* distinguishable
  here (15 tasks, p=0.013). The instrument's verdict is about evidence at a given N,
  and it says so.
- **Instrumentation quality feeds the result.** Before the oracle's `\boxed` fix,
  qwen2.5-coder's answers were under-scored, which would have manufactured a false
  gemma-vs-qwen difference. Fixing the scorer is what makes the tie real. This is
  the axis-2 lesson (errors compound, the visible failure is downstream) showing up
  inside our own pipeline.

## 6. Methodology-critique mode

Given a *description* of how a published benchmark scored agents (scoring method,
trials per task, whether the judge/attribution were validated), EvalTrust
re-analyzes it under all three axes and flags fragility: judge unvalidated → score
may not track truth; single-run → a difference may not survive re-runs; attribution
reported-but-unvalidated → causes asserted beyond the trace. Fields the description
omits are reported **UNKNOWN**, never assumed. Claims about a benchmark's *process*
are tagged INFERENCE; only what the description states outright is OBSERVATION.

Two worked examples ship in the report. The first is a hypothetical benchmark
(substring scoring, single-run, no variance, unvalidated attribution) and
produces axis-tagged fragility findings with primary-source citations. The second
is built **only from verified published facts** — AgentProp-Bench (arXiv
2604.16706) measured substring scoring against its human subset at κ = 0.049 —
and feeding that real number in, the mode reports the axis-1 validation as
chance-level (OBSERVATION) while marking the trials-per-task it does not state as
UNKNOWN. This demonstrates auditing a real, cited methodology without asserting
anything the source does not.

## 7. Negative controls

The claim "EvalTrust detects unreliable evaluation" is only credible if the
detectors are silent when evaluation is fine. The test suite encodes both
directions:

- **Axis 1:** a judge matching gold everywhere is not flagged (κ ≈ 1, no dominant
  failure); an inverting judge is flagged (κ < 0); a paraphrase-blind judge has its
  failure *localized* to the paraphrase category; a constant judge reads as
  chance-level (κ ≈ 0), not "perfect."
- **Axis 3:** identical models are ruled **not distinguishable**; a small
  noise-level gap at small N is ruled **not distinguishable** (the "fake
  difference" control); a clean large separation over enough tasks is ruled
  distinguishable.
- **Attribution:** OBSERVED rules fire only on the right structural signals; an
  opaque trace is UNKNOWABLE; the unobservable tool-selection case is never
  asserted OBSERVED.

## 8. What EvalTrust does NOT establish

- It is **not a capability benchmark.** All numbers are facts about *this* corpus
  and *these* judges — not any model's general ability.
- Gold labels are single-annotator, small-N; no inter-annotator agreement is
  possible with one annotator.
- LLM-judge verdicts are cached; regenerating them may differ. That
  non-reproducibility of *generation* is itself axis 3's subject.
- The corpus is small and partly hand-authored/simulated; the variance corpus uses
  simulated Bernoulli outcomes from documented per-cell probabilities to exercise
  the statistics honestly, not real agent rollouts.
- Tool-selection failures are not trace-observable and are never claimed OBSERVED.
- Model comparisons are pairwise with no family-wise error correction.

## 9. Reproduce

```bash
python scripts/build_corpus.py && python scripts/run_judges.py
python scripts/build_report.py && python scripts/recompute.py && pytest -q
```

Committed `data/` lets `build_report.py`/`recompute.py` run with no model access.

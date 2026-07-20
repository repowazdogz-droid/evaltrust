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

Three simulated models over 6 tasks × 15 trials, drawn from documented per-cell
success probabilities. `model_gamma` is a same-distribution twin of `model_alpha`;
`model_beta` is genuinely weaker on some cells.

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

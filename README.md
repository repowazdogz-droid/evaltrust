# EvalTrust

**A reliability benchmark for agent *evaluation* — not agent capability.**

## Agreement and accuracy study — claims map

A pre-registered two-experiment study on LLM-as-judge reliability. Method and
boundaries: [`writeup/WRITEUP-AGREEMENT.md`](writeup/WRITEUP-AGREEMENT.md).
Pre-registration and its two amendments were each committed before the data they
govern existed ([`PREREGISTRATION.md`](PREREGISTRATION.md),
[01](PREREGISTRATION-AMENDMENT-01.md), [02](PREREGISTRATION-AMENDMENT-02.md)); every
departure with its timing is in [`DEVIATIONS.md`](DEVIATIONS.md); every cited source
and how it was verified is in [`CITATIONS.md`](CITATIONS.md).

Each headline below names the exact report field that produces it and the test or
script that guards it. Every number recomputes from committed raw model outputs
with no model access: `python scripts/agreement/build_report.py`, then
`python scripts/agreement/sweep_writeup.py` checks the writeup against the report
mechanically.

| Headline | Value | Report field (`writeup/agreement_report.json`) | Backed / guarded by |
|---|---|---|---|
| Judge errors are strongly correlated | mean phi 0.567, 95% CI [0.483, 0.638], 171/171 pairs positive | `e1.pairs.POOLED.E1_P2a.mean_phi`, `.ci95_judge_level` | `test_phi_recovery`, `test_excess_equals_twice_covariance`; CI is judge-clustered, `check_clustering.py` |
| "Agreement tracks accuracy" is mostly algebra | corr(kappa, acc) 0.824 collapses to corr(excess, acc) 0.077 | `e1.pairs.POOLED.E1_S1.pearson_kappa_vs_meanacc`, `.pearson_excess_vs_meanacc` | `test_agreement_floor_never_violated`, `test_independent_errors_force_kappa_accuracy_correlation` |
| High agreement did not admit low accuracy (this roster) | 18 kappa≥0.8 pairs, min mean acc 0.881; control fired | `e1.pairs.POOLED.E1_P1` | `scope-of-defeat` admissibility fixed pre-data; adversarial control detected |
| Domain shift holds | GSM8K phi 0.434, MBPP phi 0.692 | `e1.pairs.{GSM8K,MBPP}.E1_P2a.mean_phi` | listwise intersection excludes controls, `test_listwise_intersection_excludes_controls` |
| A related meta-judge catches fewer errors (**corrected 2026-09-02, see note below**) | false passes −0.102, 95% CI [−0.151, −0.051], p 0.0107 | `e2.contrasts.catch_false_pass.paired` | meta-judge-clustered bootstrap + sign-flip permutation; `check_clustering.py` |
| Mechanism (agreeableness vs selective failure) is open | headroom diff +0.207, CI [−0.196, +0.638], p 0.395 | `e2.endorsement_mechanism.headroom_normalised` | reported as inconclusive, not as a finding |


> **Correction, 2 September 2026.** The E2 contrast above groups three relationships under
> "related": same vendor, same base model, and same model (the meta-judge grading its own
> verdicts). A post-publication decomposition shows the effect is carried by the same-model
> cells. Excluding them, the related-minus-unrelated difference on false passes is −0.058,
> p 0.28, and does not support a vendor-level attribution. The number in the table is
> reproducible from the committed data and is left in place; the interpretation "related
> vendor" is withdrawn. The study is closed and this repository is archived as a record.

The load-bearing analytic result, stated on its own: for binary verdicts against
binary truth, two judges both wrong on an item **must** agree on it, so
`P_agree ≥ accA + accB − 1`. Agreement is therefore not free to vary independently
of accuracy, and a raw kappa-accuracy correlation is partly forced. What *is* free
is `excess = P_agree − P_independent = 2·Cov(a,b)`, the error correlation.

What this does **not** establish: it is not a capability benchmark (facts about
600 items and these judge checkpoints); "shares a base model" is a verifiable
claim only for the open-weight judges and a declared-vendor proxy otherwise;
ground truth is a machine key, not human-labelled; and E2's mechanism is open.

---

## The EvalTrust framework

The study above is this framework's first pre-registered result, applying axis 1
below to 600 items with machine-checkable ground truth.

Most agent benchmarks report a success score while the scoring itself is
unvalidated, failure attribution is guessed, and run-to-run non-determinism is
hidden. EvalTrust measures *where agent evaluation is fragile or misleading*, and
produces defensible numbers that recompute byte-identically from committed raw
traces.

Every claim it emits is tagged **Observation / Inference / Unknown**, and it
always ships a limitations section.

### The three axes

| Axis | Question | Output |
|------|----------|--------|
| **1. Judge reliability** | Do the *scorers* agree with human gold, and where do they systematically fail? | A per-judge reliability profile (κ + CI + per-stress-category error breakdown), never one accuracy scalar. |
| **2. Failure-attribution honesty** | *Where* did a multi-step trajectory fail, and does the trace actually support that? | Every attribution tagged **Observed / Inferred / Unknowable**; headline = the fraction genuinely attributable from the trace. |
| **3. Variance-honest scoring** | Does a claimed model difference survive repeated trials? | pass@k / pass^k per (model, task), and a first-class **"we cannot tell them apart"** verdict when a difference is noise. |

Plus a **methodology-critique mode** that audits a *published* benchmark's
description against all three axes.

### Why it is trustworthy

- **Generation is separated from analysis.** Stochastic steps (LLM-judge calls,
  agent runs) happen once and their raw outputs are committed to `data/`. The
  analysis layer is pure and deterministic — same traces in, byte-identical
  numbers out, enforced by `scripts/recompute.py` against a self-digest.
- **No collapsed flags.** Per-trial outcomes are stored per trial; aggregation is
  the analysis layer's job, so variance is never silently averaged away.
- **Recompute validates arithmetic, not instrumentation.** The tool says so, out
  loud: a reproduced number is not an independently validated one.

### Two corpora: instrument validation + external validity

- **CONTROLLED** — hand-authored stress cases and simulated variance, with ground
  truth known by construction. This validates that the detectors *fire correctly*
  (it is the right tool for negative controls).
- **REAL** — real local-model runs on GSM8K (Cobbe et al., 2021, arXiv 2110.14168),
  with objective integer ground truth and genuine run-to-run variance. This tests
  *external validity*: what the instrument says on real model data.

Axes 1 and 3 report **both**, clearly labelled. Axis 2 (attribution) stays on the
controlled corpus — GSM8K gives single-turn reasoning, not tool-use traces — so
real-trajectory attribution is **NOT DONE** and marked as such. Real-corpus
correctness labels are **assistant-adjudicated** against the objective GSM8K
integer, never called "human gold"; independent human labelling is **NOT DONE**.

### What a real run finds (this corpus)

On the 38-item human-gold judge corpus:

- The **substring** judge (κ=0.427) false-*fails* every correct answer phrased
  away from the reference tokens (paraphrase 6/6) — the same qualitative failure
  AgentProp-Bench (arXiv 2604.16706) measured as chance-level agreement (κ=0.049)
  at 2,000-task scale. The **regex-refusal** judge (κ=0.174) is the mirror image,
  false-*passing* every fluent-but-wrong answer (12/12).
- Capable **LLM judges** (qwen3:14b, gemma3:12b, ensemble) show zero
  disagreements here — but the report refuses to read κ=1.000 [1.000, 1.000] as
  "reliable": a degenerate CI over zero disagreements is *"no counterexample at
  N=38"*, not proof. A weaker LLM judge (llama3, κ=0.947) already slips on a
  plausible-wrong item.
- On the variance corpus, `beta vs gamma` shows an observed +0.20 gap that is
  **not statistically distinguishable** at k=15 (p=0.12) — a "difference" that
  does not survive run-to-run variance — while a same-distribution twin correctly
  reads as indistinguishable and a real gap is detected.

On the **REAL** corpus (three local models on 15 GSM8K problems, 225 trajectories;
45 assistant-adjudicated for axis 1):

- **substring is fooled by chain-of-thought** — it false-passes wrong answers when
  the correct number appears mid-derivation (κ=0.646), while the numeric oracle,
  reading the *final* answer, does not.
- **LLM judges err in both directions**: gemma3-as-judge too strict (false-fails 4
  correct answers, κ=0.622), llama3-as-judge too lenient (κ=0.646). The ensemble
  reaches κ=1.000 — flagged as "no counterexample at N=45," not proven reliable.
  (2 of the 3 judge models also generated answers, so self-preference bias is
  possible and uncorrected — see the limitations in `writeup/report.md`.)
- **Real run-to-run variance**: llama3 (0.733) separates from gemma3/qwen2.5-coder
  (both 0.933, and statistically indistinguishable from each other); 9/45 cells
  flip outcome across trials. The oracle's own `\boxed{}` mis-extraction was caught
  by adjudication and is reported, not hidden.

Exact figures live in [`writeup/report.md`](writeup/report.md) and recompute from `data/`.

### What EvalTrust does NOT establish

- It is **not** a capability benchmark. Numbers are facts about *this* corpus and
  *these* judges, not any model's general ability.
- Gold labels are **single-annotator, small-N** — the trusted base, not verified
  truth.
- LLM-judge verdicts are cached; regenerating them may differ (that is axis 3's
  subject).
- Tool-selection failures are **not** trace-observable without a correct-tool
  oracle and are never asserted as observed.

See [`writeup/WRITEUP.md`](writeup/WRITEUP.md) for the full method (including §0.5,
what is real vs constructed vs NOT DONE, and the limitations) and
[`writeup/REFERENCES.md`](writeup/REFERENCES.md) for primary-source citations
(including a correction to the WAREX/ReliabilityBench conflation in the original
brief).

---

## Install

```bash
pip install -e .              # analysis only (numpy, scipy)
pip install -e '.[dev]'       # + pytest, mypy
# Regenerating LLM-judge verdicts additionally needs a local Ollama server.
```

## Reproduce every number

Analysis (no model access needed — committed traces + cached verdicts):
```bash
python scripts/build_report.py     # assemble writeup/report.{json,md}
python scripts/recompute.py        # rebuild and assert byte-identical digest
pytest -q                          # unit tests + negative controls
```

Regenerate from scratch (needs Ollama + network for the real corpus):
```bash
python scripts/build_corpus.py      # controlled raw traces + gold + ground truth
python scripts/run_judges.py        # controlled judges (deterministic + LLM)
python scripts/fetch_gsm8k.py       # real task set (GSM8K test slice, committed)
python scripts/run_real_agents.py   # real model trajectories (3 models x 15 tasks x k)
python scripts/adjudicate_subset.py # emit subset to adjudicate -> data/real/adjudicated.json
python scripts/run_real_judges.py   # judges over the adjudicated real subset
```

## Layout

```
src/evaltrust/
  canonical.py     deterministic JSON + digests (the reproducibility contract)
  types.py         typed data model (provenance + epistemic tags are mandatory)
  stats.py         kappa, bootstrap CIs, pass@k/pass^k, model-distinguishability
  judges/          substring, regex, Ollama LLM judge, ensemble
  axes/            judge_reliability, attribution, variance
  critique.py      methodology-critique mode
  report.py        assembles axes -> tagged claims + limitations + self-digest
data/              raw traces, gold, ground truth, cached judge verdicts
scripts/           build_corpus, run_judges, build_report, recompute
tests/             unit tests + negative controls
```

## How this was built

Built with AI assistance under human gating: every number recomputes from
committed traces (`scripts/recompute.py`), and every figure in the agreement
writeup is checked against the report mechanically, including a residual scan so
that an unmapped number cannot pass silently
(`scripts/agreement/sweep_writeup.py`).

MIT-licensed.

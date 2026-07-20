# EvalTrust

**A reliability benchmark for agent *evaluation* — not agent capability.**

Most agent benchmarks report a success score while the scoring itself is
unvalidated, failure attribution is guessed, and run-to-run non-determinism is
hidden. EvalTrust measures *where agent evaluation is fragile or misleading*, and
produces defensible numbers that recompute byte-identically from committed raw
traces.

It is deliberately more honest about measurement than the benchmarks it studies.
Every claim it emits is tagged **Observation / Inference / Unknown**, and it
always ships a limitations section.

## The three axes

| Axis | Question | Output |
|------|----------|--------|
| **1. Judge reliability** | Do the *scorers* agree with human gold, and where do they systematically fail? | A per-judge reliability profile (κ + CI + per-stress-category error breakdown), never one accuracy scalar. |
| **2. Failure-attribution honesty** | *Where* did a multi-step trajectory fail, and does the trace actually support that? | Every attribution tagged **Observed / Inferred / Unknowable**; headline = the fraction genuinely attributable from the trace. |
| **3. Variance-honest scoring** | Does a claimed model difference survive repeated trials? | pass@k / pass^k per (model, task), and a first-class **"we cannot tell them apart"** verdict when a difference is noise. |

Plus a **methodology-critique mode** that audits a *published* benchmark's
description against all three axes.

## Why it is trustworthy

- **Generation is separated from analysis.** Stochastic steps (LLM-judge calls,
  agent runs) happen once and their raw outputs are committed to `data/`. The
  analysis layer is pure and deterministic — same traces in, byte-identical
  numbers out, enforced by `scripts/recompute.py` against a self-digest.
- **No collapsed flags.** Per-trial outcomes are stored per trial; aggregation is
  the analysis layer's job, so variance is never silently averaged away.
- **Recompute validates arithmetic, not instrumentation.** The tool says so, out
  loud: a reproduced number is not an independently validated one.

## Install

```bash
pip install -e .              # analysis only (numpy, scipy)
pip install -e '.[dev]'       # + pytest, mypy
# Regenerating LLM-judge verdicts additionally needs a local Ollama server.
```

## Reproduce every number

```bash
python scripts/build_corpus.py     # write raw traces + gold + ground truth
python scripts/run_judges.py       # deterministic judges (+ LLM judges if Ollama is up)
python scripts/build_report.py     # assemble writeup/report.{json,md}
python scripts/recompute.py        # rebuild and assert byte-identical digest
pytest -q                          # unit tests + negative controls
```

The committed `data/` already contains raw traces and cached judge verdicts, so
`build_report.py` and `recompute.py` run with no model access.

## What a real run finds (this corpus)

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

Exact figures live in `writeup/report.md` and recompute from `data/`.

## What EvalTrust does NOT establish

- It is **not** a capability benchmark. Numbers are facts about *this* corpus and
  *these* judges, not any model's general ability.
- Gold labels are **single-annotator, small-N** — the trusted base, not verified
  truth.
- LLM-judge verdicts are cached; regenerating them may differ (that is axis 3's
  subject).
- Tool-selection failures are **not** trace-observable without a correct-tool
  oracle and are never asserted as observed.

See `writeup/WRITEUP.md` for the full method and `writeup/REFERENCES.md` for
primary-source citations (including a correction to the WAREX/ReliabilityBench
conflation in the original brief).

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

MIT-licensed.

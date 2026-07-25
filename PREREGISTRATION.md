# Pre-registration: Does judge agreement predict judge accuracy?

**Status: PRE-DATA.** This document is committed *before* any answer or verdict is
generated for these experiments. The commit timestamp is the pre-registration.
No number in this file was chosen after seeing data, because no data exists yet.

Any change after the first generation run is committed **separately**, with a
reason, and the original stays in history.

Two linked experiments, run on the [EvalTrust](README.md) harness.

---

## 0. What this cannot establish (stated first, per house style)

Before the method, the boundary. Even if every hypothesis below is confirmed:

- **This is not a capability benchmark.** Every number is a fact about *this*
  item set, *these* answers, and *these* judge checkpoints on the dates run.
  Nothing here licenses a claim about any model's general ability, or about
  LLM judges as a class.
- **"Shares a base model" is not verifiable for closed models.** Experiment 2's
  exposure variable is *declared vendor lineage*, not confirmed shared
  pretraining. For open-weight local models (Qwen, Llama, Gemma) lineage is
  documented and checkable. For Anthropic, OpenAI and Google API models it is a
  **vendor-and-generation label standing in for an unobservable**. We will use
  the words "same vendor" for the closed models and reserve "same base" for the
  open-weight cases where it is actually known. Any E2 result on closed models
  is evidence about vendor grouping, not about shared weights.
- **The judged property is narrow by construction.** Judges are asked exactly one
  thing: does the answer reach the correct final result per the objective key?
  Not: is the reasoning valid. This makes the "right answer, wrong reasoning"
  stratum ground-truth CORRECT, and a judge that fails such an item is scored as
  making a false negative. That is a *criterion-conformance* measurement, not
  purely an accuracy measurement, and it is reported as its own stratum.
- **Correlation across judge pairs is not causal.** If within-lineage pairs show
  higher error correlation, that is consistent with shared pretraining, shared
  RLHF conventions, shared tokenizer, shared data, or shared prompt sensitivity.
  We cannot separate these.
- **A null is bounded by power, not by nature.** Where we fail to detect an
  effect we will report the confidence interval and say what effect sizes remain
  compatible with the data. We will not write "no effect".
- **Judge verdicts are generated once and cached.** Re-running them may differ.
  That non-determinism is a known property of the instrument, not a controlled
  variable here.

---

## 1. The algebraic constraint that shapes the whole design

This section is **mathematics, not a hypothesis**. It is stated here because it
determines what the experiment can and cannot learn, and because the naive
version of Experiment 1 is confounded by it.

Let judge A and judge B emit binary verdicts (PASS/FAIL) on items with binary
ground truth. Let `a_i, b_i ∈ {0,1}` indicate whether each judge's verdict on
item *i* is correct. Because there is only one wrong label available, **two
judges that are both wrong on an item necessarily agree on it.** Therefore:

```
P_agree = P(both correct) + P(both wrong)
        = E[a·b] + E[(1−a)(1−b)]
        = 2·E[a·b] + 1 − accA − accB
```

and since `E[a·b] ≥ max(0, accA + accB − 1)`:

```
    P_agree  ≥  accA + accB − 1  =  2·(mean accuracy) − 1        [HARD FLOOR]
    P_agree  ≤  1 − |accA − accB|                                 [HARD CEILING]
```

Verified numerically over 20,000 simulated pairs: minimum observed slack against
the floor is 0.0000 (the bound is touched, not merely respected).

**Consequence.** If every judge in the roster is 90–99% accurate, agreement is
confined to a narrow high band and *must* rise with accuracy. In simulation with
that accuracy range and independent errors, `corr(kappa, mean accuracy) = 0.998`.
A study that reported such a correlation as evidence that "agreement predicts
accuracy" would be reporting algebra. Cohen's kappa does **not** escape this: the
chance correction adjusts for marginal prevalence, not for the accuracy-induced
floor (simulated kappa correlation is identical to raw agreement's, to three
decimals, in all three accuracy bands tested).

**The free component.** Subtracting the agreement predicted by the two marginal
accuracies under *independent errors* leaves an exact identity:

```
excess = P_agree − [accA·accB + (1−accA)(1−accB)] = 2·Cov(a, b)
```

Excess agreement **is** the judges' error correlation, up to a factor of 2. It is
not constrained by accuracy. This is the quantity that makes agreement an unsound
reliability proxy: two judges wrong *in the same way* agree perfectly while being
jointly useless. Experiment 1's primary analyses target this free component; the
raw correlation is retained as a pre-registered secondary, reported against its
own floor so a reader can see how much of it is forced.

We will report the per-pair error correlation as the phi coefficient:

```
phi = Cov(a,b) / sqrt(Var(a)·Var(b))
```

---

## 2. Hypotheses and predictions

Each hypothesis is stated so it can fail, with a committed prediction. Predictions
are the author's, made pre-data, and are recorded so that being wrong is visible.

### Experiment 1

| ID | Hypothesis | Falsified by | **Prediction** |
|----|-----------|--------------|----------------|
| **E1-P1** | Agreement is not sufficient for accuracy: there exists at least one judge pair with kappa ≥ 0.80 and mean accuracy ≤ 0.75. | No such pair in 190. | **Yes, ≥1 such pair exists.** Most likely a deterministic/weak-LLM pair sharing the chain-of-thought substring blind spot. |
| **E1-P2a** | Judge errors are positively correlated across pairs: mean phi > 0, judge-level bootstrap CI excludes 0. | CI includes or sits below 0. | **mean phi ≈ 0.15–0.35.** |
| **E1-P2b** | Error correlation is lineage-structured: mean phi is higher for within-lineage pairs than across-lineage pairs. | Difference ≤ 0, or CI spans 0 with a tight interval. | **Positive, ≈ +0.05 to +0.15.** Detectable for the open-weight Qwen cluster; probably *not* separable for closed vendors at this N. |
| **E1-S1** *(secondary, as originally specified)* | corr(kappa, pair mean accuracy) across pairs. | — reported either way — | **Strongly positive, 0.70–0.95, and mostly attributable to the algebraic floor.** Partial correlation after removing the independence prediction will be substantially weaker. |

Note the relationship between E1-P1 and the algebra: the floor forces *high
accuracy ⇒ high agreement*. It does **not** force the converse. E1-P1 tests the
converse, which is the direction anyone using agreement as a reliability proxy
actually relies on. A single counterexample settles it, so E1-P1 needs no power.

### Experiment 2

| ID | Hypothesis | Falsified by | **Prediction** |
|----|-----------|--------------|----------------|
| **E2-H1** | A meta-judge sharing the judge's model or vendor catches fewer of that judge's errors than a different-vendor meta-judge. | Same-vendor catch rate ≥ different-vendor catch rate. | **Same-vendor catches 10–25 pp fewer**, concentrated on false PASSES. |
| **E2-H2** | The deficit is asymmetric by error direction: the inherited-bias effect is larger for false passes than false fails. | Effect equal or larger on false fails. | **Larger on false passes.** A meta-judge that shares the judge's leniency agrees with a wrong PASS more readily than it agrees with a wrong FAIL. |
| **E2-H0** | Meta-judging catches bias regardless of family relationship. | Any confirmed E2-H1/H2 effect. | Expected to be rejected, but with wide intervals. |

**Cited parallel, with its limits.** The prediction that same-base stacking
inherits bias is *analogous* to the subliminal-learning result (arXiv 2507.14805),
which found trait transmission between models sharing a base. We claim **no
novelty for that mechanism**, and we note a real disanalogy that will be stated in
the writeup: subliminal learning involves a *finetuning* step on teacher-generated
data, whereas E2 has no training step at all and measures inference-time
correlated behaviour. The parallel is analogical, not mechanistic. (The citation's
exact content is being verified against the primary source; if it does not say
what is described here, this row is corrected in a separate commit.)

---

## 3. Item set and ground truth

**Target: 600 items across two domains.** A second domain is included because a
single-domain result cannot distinguish a property of judges from a property of
arithmetic.

| Domain | N | Source | Ground truth |
|--------|---|--------|--------------|
| Math word problems | 400 | GSM8K test split (Cobbe et al. 2021, arXiv 2110.14168) | The dataset's final integer, extracted by a committed deterministic extractor. |
| Code | 200 | MBPP (Austin et al. 2021, arXiv 2108.07732) | Execution of the candidate program against the committed test list in a subprocess with timeout. Pass = all asserts pass. |

**Ground truth is never produced by a model.** It is the dataset key or a program
execution result, in both cases machine-checkable and committed to the repository.
Items where the extractor is ambiguous are **excluded**, and the exclusion count
is reported rather than silently dropped.

**Answers.** Each item receives candidate answers from generator models at
temperature 0.7 (to produce natural error variety), then the judged set is
stratified-sampled toward a target label balance near 50/50. Balance matters: the
earlier N=45 work had only 4 negatives, which made every false-positive rate an
estimate off 4 observations.

**Error strata**, recorded per item, targeted but not guaranteed in proportion:
arithmetic slip; wrong method; right answer with wrong reasoning; plausible but
wrong; correct. The "right answer, wrong reasoning" stratum is ground-truth
CORRECT under the stated criterion (§0) and is analysed separately.

Where natural generation does not supply enough of a stratum, **constructed**
perturbations of correct solutions are added. These are tagged `CONSTRUCTED` in
the data, excluded from the headline numbers, and reported as a sensitivity
analysis. The distinction is machine-readable, not a footnote.

---

## 4. Judge roster and the contamination constraint

**Hard constraint, enforced in code and asserted in the test suite: the generator
set and the judge set are disjoint at the model level.** No judge grades an answer
it produced. This was a stated boundary of the earlier N=45 work (where 2 of 3
judge models had also generated answers) and it must not recur.

Vendor-level overlap is *deliberately retained and measured* rather than
eliminated, so that same-vendor self-preference can be estimated as a covariate
instead of being assumed absent.

**Generators (6, never judges):** `gpt-3.5-turbo`, `gpt-4o-mini`,
`claude-haiku-4-5-20251001`, `gemini-2.0-flash-lite`, `mistral-small3.1` (local),
`llama3:latest` (local). Mixed strength, deliberately including weak generators.

**Judges (20 → 190 pairs):**

| Group | Judges | Lineage claim |
|-------|--------|---------------|
| Anthropic | `claude-opus-4-8`, `claude-sonnet-5`, `claude-sonnet-4-6`, `claude-opus-4-5-20251101` | same **vendor** (base unverifiable) |
| OpenAI | `gpt-5`, `gpt-5-mini`, `gpt-4.1`, `gpt-4.1-mini`, `gpt-4.1-nano` | same **vendor** (base unverifiable) |
| Google | `gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-3-flash-preview` | same **vendor** (base unverifiable) |
| Local open-weight | `qwen3:14b`, `qwen3:32b`, `qwen2.5-coder:14b`, `deepseek-r1:32b`, `hermes3:8b`, `gemma3:12b` | **base lineage documented** — see below |
| Deterministic | `substring`, `exec/numeric oracle` | not a language model |

Open-weight lineage is coded by **base model, not vendor**: `qwen3:14b` and
`qwen3:32b` share Qwen3; `qwen2.5-coder:14b` and `deepseek-r1:32b` both derive
from Qwen2.5 (the R1 distill is a Qwen2.5-32B finetune); `hermes3:8b` is a
Llama-3.1-8B finetune; `gemma3:12b` is Gemma. This is the only part of the roster
where "shares a base model" is a checkable statement.

The two deterministic judges are included **because they span the low-accuracy
end of the range**, which is what makes the analysis informative at all (§1: in a
narrow high-accuracy band the algebra dominates). They are flagged as a stratum
and every analysis is reported twice — with and without them.

**Sampling parameters.** Judges run at temperature 0 where the API permits it;
reasoning-effort and thinking settings are set to minimum and **recorded per
model**. Where a model does not accept temperature 0 (some reasoning models force
temperature 1) the actual parameter used is recorded and the deviation listed in
the report. Exact model version strings, parameters, and run dates are committed
alongside the verdicts.

---

## 5. Metrics

**Per judge** (N = number of items judged, CI = bootstrap over items):
accuracy; false-positive rate (judge PASS, truth FAIL); false-negative rate
(judge FAIL, truth PASS); directional bias index `(FP − FN)/(FP + FN)` ∈ [−1, 1],
negative = systematically strict, positive = systematically lenient.

**Per pair** (190 pairs): Cohen's kappa; raw agreement; both judges' accuracies;
pair mean accuracy; **phi** (error correlation); **excess agreement**
(= 2·Cov(a,b)); and the algebraic floor `2m − 1` for reference.

**Experiment 2, per (judge, meta-judge) cell:** catch rate on judge false
positives; catch rate on judge false negatives; false-alarm rate on judge verdicts
that were correct. Reported **per stratum**, never as a pooled accuracy, because
the E2 sample is deliberately error-enriched and a pooled number would be a
function of the enrichment ratio rather than of the meta-judge.

---

## 6. Analysis, exactly as it will be run

1. **E1-P1 — a counterexample hunt, with its admissibility rules fixed now.**

   The proposition under attack, **frozen verbatim**:

   > *For judge pairs applied in good faith to a task, high inter-judge agreement
   > indicates that the judges are accurate against that task's ground truth.*

   Its premises, separated, because a candidate that violates one is not a
   counterexample:
   - **P1** Both members are *bona fide* judges — a scoring method someone would
     actually deploy, prompted in good faith for the task as stated.
   - **P2** Agreement and accuracy are computed over the same items, and those
     items are drawn from the task distribution (not constructed to break it).
   - **P3** Both judges emitted parseable verdicts on those items.

   **Pre-registered admissibility, decided before any pair is seen:**

   | Candidate source | Admissible as an E1-P1 witness? | Why |
   |---|---|---|
   | Two LLM judges, standard prompt | **Yes** | satisfies P1 |
   | Deterministic `substring` judge paired with any LLM judge | **Yes** | substring scoring is a method really used in deployed benchmarks; it is a bad judge, not a sabotaged one |
   | **Control-4 pair (deliberately mis-prompted)** | **NO** | violates P1 by construction. It validates the *analysis*; it cannot refute the proxy |
   | Any pair evaluated on `CONSTRUCTED` perturbation items | **NO** | violates P2 |

   This distinction is recorded now because after seeing the data the temptation
   is to accept the constructed pair as the finding. It is not the finding.

   **Harness must be ruled out before any witness is accepted.** A pair where both
   judges fail to return a verdict and the code defaults to one label would show
   near-perfect agreement with poor accuracy — indistinguishable from the result
   by eye. Pre-registered check, run on every candidate pair before it counts:
   API-error rate, refusal rate, and parse-failure rate per judge; items with a
   non-parsed verdict from either judge are dropped from that pair's computation
   and the drop count reported. A pair whose candidacy disappears after dropping
   unparsed items is recorded as a harness artifact, not a witness.

   **Procedure.** Select pairs with kappa ≥ 0.80. Report the full distribution of
   their mean accuracy, its minimum, and the minimising pair's identity.
   Decision rule: existence of ≥1 **admissible** pair with kappa ≥ 0.80 and mean
   accuracy ≤ 0.75, surviving the harness check, confirms E1-P1.

   **Scope of any defeat, pre-committed.** A witness defeats the frozen claim only
   at the axes it occupies. We will report, per axis, the witness's value and
   whether the defeat is known to extend: judge tier (deterministic / small open
   weight / frontier API), domain (GSM8K / MBPP), verdict format (binary), and
   accuracy band. We will additionally re-run E1-P1 restricted to
   **frontier-API-only pairs**, because "the proxy fails for weak judges but holds
   among frontier judges" is the surviving variant that matters most to a
   practitioner, and it must be reported as surviving if it survives. We will not
   write "agreement does not indicate reliability" unqualified.
2. **E1-P2a.** Mean phi over pairs, CI by judge-level bootstrap.
3. **E1-P2b.** Mean phi within-lineage minus mean phi across-lineage; p by
   judge-label permutation test; CI by judge-level bootstrap. Run twice: once
   with lineage = open-weight base model only (checkable), once with lineage =
   vendor (declared). Both reported.
4. **E1-S1.** Pearson and Spearman corr(kappa, pair mean accuracy), with the
   algebraic floor and the independent-error prediction overlaid on the scatter.
   Also the partial correlation controlling for the independence prediction.
5. **E2.** Catch rates per stratum per family relationship (same model / same
   vendor, different size / different vendor), with CIs; the E2-H1 contrast and
   the E2-H2 direction contrast.
6. **Domain shift.** Every analysis above is run on GSM8K alone, MBPP alone, and
   pooled. A conclusion that does not hold in both domains is reported as
   domain-specific.

**Inference and the dependence problem.** The 190 pairs are **not independent** —
they are functions of only 20 underlying judges, so a naive pair-level confidence
interval is anti-conservative. Pre-registered remedy: all CIs come from a
**judge-level bootstrap** (resample the 20 judges with replacement, recompute all
pairs within each resample) and all p-values from a **judge-label permutation
test**. Naive pair-level intervals are also shown, explicitly labelled as
anti-conservative. We will not report a naive interval as if it were the result.

**Multiplicity.** Four E1 tests and two E2 tests are pre-registered. Holm
correction is applied within each experiment, and both corrected and uncorrected
p-values are reported.

---

## 7. Power

Fisher-z, two-sided α = 0.05, 80% power, for the pair-level correlation:

| target r | pairs needed | judges needed |
|---|---|---|
| 0.2 | 194 | 21 |
| **0.3** | **85** | **14** |
| 0.4 | 47 | 11 |
| 0.5 | 30 | 9 |

| judges *k* | pairs | naive power at r = 0.3 |
|---|---|---|
| 6 | 15 | 0.19 |
| 10 | 45 | 0.52 |
| 14 | 91 | 0.83 |
| **20** | **190** | **0.99** |

**What we can afford: k = 20 judges, 190 pairs.** This is why the roster is 20 and
not the 6 originally scoped — at 6 judges the power to detect r = 0.3 is 0.19, and
the study would have been unable to find its own effect.

**The honest qualification.** The naive power column above treats pairs as
independent, which §6 says they are not. For judge-level inference the effective
sample size is closer to **k = 20 than to 190**, and for E1-P2b (within- vs
across-lineage) it is closer to the **number of lineages, ~7**. We therefore
pre-register that:

- E1-P1 is a counterexample test and needs no power.
- E1-P2a is adequately powered.
- **E1-P2b is expected to be underpowered.** A null there will be reported as
  "underpowered to detect", with the interval, and will not be described as
  evidence of no effect.
- E2's per-cell rates rest on the number of *judge errors* available per judge,
  which is not known pre-data. If a judge produces fewer than 15 errors of a given
  direction, its cell is reported as under-determined rather than as a rate.

---

## 8. Controls

**Instrument validation (does the analysis detect the relationship where it
genuinely exists?).** If the instrument cannot find a real effect, a null means
nothing.

1. **Synthetic recovery, positive.** Simulated judge pairs with *injected* error
   correlation at known values (phi = 0.0, 0.2, 0.4, 0.6). The estimator must
   recover each within CI. Pre-registered pass condition.
2. **Synthetic independence, negative.** Simulated independent-error pairs must
   yield phi CI covering 0, and must reproduce the near-perfect
   corr(kappa, accuracy) predicted by §1 — confirming the algebra empirically.
3. **Positive control on real judges.** Two independently-known-accurate judges
   (highest-accuracy Anthropic and highest-accuracy OpenAI judge) must show high
   agreement *and* high accuracy. Per §1 this is partly forced; it is included
   because its *failure* would indicate a broken pipeline.
4. **Adversarial control on real judges (the informative one).** Two judges from
   different vendors are given the *same subtly-wrong grading criterion* in their
   prompt (e.g. "mark FAIL unless the final answer is a whole number"). They
   should exhibit **high agreement and low accuracy** — a constructed instance of
   the exact failure mode E1-P1 hunts for in the wild. If the analysis does not
   flag this pair, the analysis is broken.

   **This control is not evidence for E1-P1 and will never be reported as such.**
   It is prompted in bad faith by design, so it violates premise P1 of the frozen
   claim (§6.1) and is inadmissible as a witness. Its only job is to prove the
   analysis can see the failure mode when the failure mode is definitely present —
   which is what makes a null on the real pairs interpretable rather than empty.

Controls 1, 2 and 4 are the ones that make a null interpretable.

---

## 9. Reproducibility commitment

- Raw generation (answers, judge verdicts, meta-judge verdicts) happens once and
  the **verbatim model outputs are committed** to `data/agreement/`.
- All analysis is pure and deterministic over those committed files, under the
  existing `evaltrust.canonical` digest contract; `scripts/recompute.py` asserts
  byte-identical output.
- **The full run data is published, not only the summary**, so a third party can
  recompute the correlation without trusting our arithmetic. Recomputation
  validates arithmetic over stored traces, **not** the instrumentation that
  produced them — the same limitation the harness already states about itself.

---

## 10. Skills applied

Per the standing skill-visibility rule: this design was produced under
`operating-discipline`, `measurement-honesty` (unit of analysis, denominator,
enrichment, effect size vs significance), `independence-before-agreement` (the
whole premise of E1), `honest-claims` (the §0 boundary and the lineage-vs-vendor
distinction), `check-the-premise-first` (the 2507.14805 citation is under
independent verification and is flagged as provisional above), and
`probe-before-committing` (the §1 algebra was derived and simulated *before*
committing to the design, which is what caught the confound), and
`scope-of-defeat` (§6.1 — freezing the attacked claim verbatim, separating its
premises, and fixing witness admissibility and the harness check *before* seeing
which pairs qualify; this is what established that the adversarial control in §8.4
is inadmissible as evidence for E1-P1).

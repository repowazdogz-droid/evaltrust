# Does stacked oversight inherit the bias it should catch?

> **Superseded.** This is the pre-data method draft for Experiment 2, kept as a
> historical artifact (its content predates any judge verdict). The final combined
> writeup with results for both experiments is
> [`WRITEUP-AGREEMENT.md`](WRITEUP-AGREEMENT.md). Read that one; this file is here
> only to show what was committed before the data existed.

*Draft — results sections are filled from `agreement_report.md` after data
collection. Everything below the results marker is written pre-data.*

## The question

A common answer to "how do we know the judge is right?" is to add another judge.
Panels vote; meta-judges grade the grader; agreement between models is read as a
reliability signal. All of it assumes the overseers fail independently of the
thing they oversee.

This study tests one link in that chain that has not been measured: when a
**meta-judge** grades whether a **judge's verdict** was correct — seeing the item,
the answer and the verdict, but never the ground truth — does its relationship to
that judge change what it catches?

Two published results predict opposite answers, in adjacent settings:

- **CROSS-FAMILY-BETTER.** Lu et al. (arXiv:2512.02304), across 37 models and 9
  benchmarks, find that "verification across model families is more effective
  than either self-verification or verification within the same family," with the
  benefit shrinking as solver and verifier become more similar.
- **IN-LINEAGE-BETTER.** Pinto (arXiv:2607.06596), on trusted monitoring for AI
  control, finds an in-lineage monitor catches 41% of sabotage attempts at a 1%
  audit budget where an off-lineage monitor catches 19% — an interaction of
  +0.172 [+0.158, +0.185] that survives the obvious confounds.

Those settings differ from ours in ways that matter, and we say so rather than
picking the convenient one. Lu et al.'s verifier checks an *answer*; ours checks
a *verdict*. Pinto's monitor is *fitted* on the target family's transcripts, so
that result may be about calibration transfer rather than about zero-shot
inheritance. Our setting is second-order, zero-shot, and ground-truth-free.

## What this does not establish

Stated before the method, because the boundary is the part most easily lost.

- **This is not a capability benchmark.** Every number is a fact about this item
  set, these answers, and these model checkpoints on the dates run. Nothing here
  licenses a claim about any model's general ability, or about LLM judges as a
  class.
- **"Same base model" is not verifiable for closed models.** For the Anthropic,
  OpenAI and Google judges we can only observe *vendor*, which is a label
  standing in for an unobservable. Only for the open-weight models (Qwen3,
  Qwen2.5, Llama 3, Gemma 3) is shared lineage a checkable fact, and those are
  reported separately. Where lineage is unknowable the pair is **excluded**, not
  recorded as "different".
- **Correlation across pairs is not causation.** Higher within-lineage error
  correlation is consistent with shared pretraining, shared RLHF conventions,
  shared tokenization, shared data, or shared prompt sensitivity. This design
  cannot separate them.
- **The judged criterion is narrow by construction.** Judges are asked only
  whether the final result is correct, not whether the reasoning is valid. That
  makes "right answer, wrong reasoning" a ground-truth-CORRECT item, so a judge
  failing it is scored as a false negative. That is a criterion-conformance
  measurement, not purely an accuracy one.
- **The error taxonomy in the original brief was not delivered.** Assigning
  "arithmetic slip" versus "wrong method" requires reading the reasoning, which
  requires a model label — and a model label is what this study refuses to put in
  its trusted base. Machine-derived proxies are reported instead
  (relative-error magnitude for GSM8K, execution failure mode for MBPP) and are
  labelled as proxies. The semantic taxonomy is **NOT DONE**.
- **A null is bounded by power, not by nature.** Where an effect is not detected
  we report the interval and the effect sizes still compatible with the data.
- **Experiment 1 is a replication, not a discovery.** See below.

## On Experiment 1: what we are not claiming

The study also measures whether inter-judge agreement predicts judge accuracy.
**We claim no novelty for this.** It is occupied, and we found that out after
pre-registering and before analysing:

- Margineantu & Dietterich (ICML 1997) introduced the **kappa-error diagram** —
  one point per classifier pair, agreement against mean error — 29 years ago.
  Kuncheva (IEEE TKDE 2013, DOI 10.1109/TKDE.2011.234) derived a bound on its
  feasible region.
- Kohli (arXiv:2605.29800) measured correlated errors across a 9-judge, 7-family
  panel, finding it worth about 2 independent votes and 8–22 pp short of the
  independent-voting ideal.
- Ding (arXiv:2607.08065) tested agreement against machine-checkable ground truth
  over 265,000 samples: agreement is a weak positive predictor (rho 0.20–0.59),
  and 48% of high-agreement frontier answers are wrong.
- Norman, Rivera & Hughes (arXiv:2606.19544) evaluated 21 judges over ~541,000
  judgments under the title *Reliability without Validity*.

Our E1 numbers are reported as an **instrument calibration** — they are E2's
independent variables — and as a **consistency check** against Kohli's reported
mean pairwise phi. Reproducing a known result on a different substrate is worth
reporting; it is not worth claiming.

## The algebra that shapes the design

One result here is analytic rather than empirical, and it determined what we
could measure. For binary verdicts against binary truth, two judges that are both
wrong on an item **necessarily agree** on it, because only one wrong label
exists. Writing `a_i`, `b_i` for the judges' correctness indicators:

```
P_agree = 2·E[a·b] + 1 − accA − accB
P_agree ≥ accA + accB − 1 = 2·(mean accuracy) − 1     [hard floor]
P_agree ≤ 1 − |accA − accB|                           [hard ceiling]
```

The floor is touched, not merely respected (minimum slack 0.0000 over 20,000
simulated pairs). So in a high-accuracy regime, agreement *must* rise with
accuracy, and a reported correlation between them is partly algebra. In
simulation with judges at 90–99% accuracy and independent errors,
`corr(kappa, mean accuracy) = 0.998`. Cohen's kappa does not escape this: its
chance correction addresses marginal prevalence, not the accuracy-induced floor.

Subtracting the agreement implied by the two accuracies under independent errors
leaves an exact identity:

```
excess = P_agree − [accA·accB + (1−accA)(1−accB)] = 2·Cov(a, b)
```

Excess agreement **is** the error correlation, and it is unconstrained by
accuracy. This is the free component, and it is what we measure. It also fixes
the direction of inference, which is easy to get backwards: under independent
errors a strong `corr(kappa, accuracy)` is the *null* prediction, so a weak
correlation is evidence of **correlated errors**, not evidence that agreement is
uninformative in some general sense.

## Method

**Items (n = 600, objective ground truth, no model labels).** 400 GSM8K test
problems (Cobbe et al., arXiv:2110.14168), ground truth = the dataset's integer
key extracted by a committed regex. 200 MBPP problems (Austin et al.,
arXiv:2108.07732), ground truth = executing the candidate against MBPP's
committed test list in a subprocess with a timeout. One MBPP item was excluded
because its own reference solution failed its own tests; exclusions are counted,
not dropped silently. A second domain is included because GSM8K is saturated for
frontier models, which compresses judge accuracy into exactly the band where the
algebraic floor bites hardest — an effect visible in our own generation data
(90.3% of API-generated GSM8K answers correct versus 71.3% on MBPP).

**Answers.** Six generator models at temperature 0.7 produce a candidate pool;
one answer per item is then selected deterministically, preferring the label
needed to move the set toward balance.

**The contamination constraint.** The generator set and the judge set are
**disjoint at model level**, enforced in code (`assert_disjoint`) and asserted in
the test suite. No judge grades an answer it produced. Vendor-level overlap is
retained deliberately so same-vendor self-preference can be estimated as a
covariate rather than assumed absent.

**Judges (20 → 190 pairs).** Four Anthropic, five OpenAI, three Google, six
open-weight local models, and two deterministic scorers (a substring matcher and
an execution oracle). The deterministic pair is included because it spans the
low-accuracy end of the range, which is what keeps the analysis out of the band
where the algebra dominates; every analysis is reported with and without them.
The roster is 20 rather than the 6 originally scoped because at k = 6 the power
to detect r = 0.3 is 0.19 — the study could not have found its own effect.

**Meta-judges (Experiment 2).** Ten meta-judges × six focal judges, **fully
crossed** on identical per-focal-judge item samples. Full crossing matters: in a
partial design, "same-vendor meta-judges catch less" could simply mean the
same-vendor cells contained weaker meta-judges. Crossing holds meta-judge ability
and focal-judge difficulty fixed while the family relationship varies, and the
primary contrast is computed **within each meta-judge**.

**Sampling and why rates are per-stratum.** The E2 sample is deliberately
error-enriched (up to 40 false passes, 40 false fails, and 40 correct verdicts
per focal judge). A pooled "meta-judge accuracy" over an enriched sample is a
function of the enrichment ratio rather than of the meta-judge, so it is never
reported. Catch rates are given per stratum, with the false-alarm rate on
correct verdicts alongside — a meta-judge that flags everything would otherwise
look vigilant.

**Unparseable output is dropped, never defaulted.** A judge that does not commit
to a parseable verdict yields `None` and the item is dropped for that judge, with
the drop counted. This is load-bearing: defaulting unparsed output to a fixed
verdict would make two broken judges agree perfectly at low accuracy, which is
indistinguishable by eye from the finding E1 hunts for.

**Inference.** The 190 pairs are functions of only 20 judges, so a naive
pair-level interval is anti-conservative. All confidence intervals come from a
**judge-level bootstrap** (resample judges, recompute all pairs) and all p-values
from permutation tests; E2's primary contrast uses a sign-flip permutation over
the paired within-meta-judge differences. Naive intervals are shown only when
labelled as such.

**Controls (what makes a null interpretable).** The estimator recovers injected
error correlations of 0.0, 0.2, 0.4 and 0.6 to within 0.03; the identity
`excess = 2·Cov` holds to 1e-9; the algebraic floor is never violated across 300
swept configurations; independent-error simulations reproduce the forced
`corr(kappa, accuracy) > 0.85` and correlated-error simulations break it. A
deliberately mis-prompted judge pair provides a real-model instance of high
agreement with low accuracy — and is **inadmissible as evidence**, because it
violates the good-faith premise of the claim under test. It exists only to prove
the analysis can see the failure mode when the failure mode is definitely there.

## Reproducing

```bash
python scripts/agreement/fetch_items.py        # item sets + objective ground truth
python scripts/agreement/generate_answers.py   # candidate answers (needs API keys + Ollama)
python scripts/agreement/build_judged_set.py   # deterministic selection
python scripts/agreement/run_judges.py         # 20 judges
python scripts/agreement/run_meta_judges.py    # Experiment 2
python scripts/agreement/build_report.py       # all pre-registered analyses
pytest tests/test_agreement.py -q              # the controls
```

Raw model outputs are committed under `data/agreement/`, so the analysis replays
with no model access and no API keys. Recomputation validates the arithmetic over
the stored traces, **not** the instrumentation that produced them.

<!-- RESULTS-MARKER: sections below are written after data collection -->

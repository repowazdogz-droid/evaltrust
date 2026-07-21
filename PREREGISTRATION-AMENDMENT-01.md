# Amendment 01 to the pre-registration

**Date:** 2026-07-21. **Amends:** `PREREGISTRATION.md` (commit `4c4e389`).

**State of the data when this amendment was written:** answer generation had
begun and aggregate answer-label rates had been seen (83.9% of API-generated
answers correct; GSM8K 90%, MBPP 71%). **No judge verdict existed. No pair
statistic, no kappa, no phi, and no correlation had been computed.** Every
hypothesis in the original document was therefore still unevaluated and
unevaluable at the moment of this change. The change is driven entirely by a
prior-art search, not by results.

The original document is unmodified and remains in history.

---

## 1. What changed, in one line

**Experiment 2 becomes the primary contribution. Experiment 1 is demoted from a
finding to an instrument, and any E1 result is claimed as replication.**

## 2. Why

A prior-art search run in parallel with the pre-registration returned three 2026
papers that occupy E1's question. Every arXiv ID, title, author list and abstract
below was fetched and read directly from the arXiv API by the author of this
amendment, **not** taken on trust from a summariser — a delegated sub-search in
the same effort was found to have fabricated citations and its output was
discarded, which is why independent verification was run on every ID.

| Paper | What it establishes | Effect on E1 |
|---|---|---|
| **arXiv:2605.29800** (May 2026), *Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM Evaluation Panels* | 9 frontier judges / 7 families on three NLI datasets. Judges "make the same mistakes on the same items"; the panel is worth ~2 independent votes; actual accuracy falls 8–22 pp short of the independent-voting ideal; best single judge matches or beats the panel. | **Occupies E1's finding AND its statistic.** The error-correlation decomposition that §1 of the pre-registration derived as the salvage is the same move this paper makes, on judges, first. |
| **arXiv:2607.08065** (9 Jul 2026), *When LLMs Agree, Are They Right?* | 265,000 samples on GPQA Diamond and AIME — machine-checkable ground truth. "Agreement is not accuracy... out of shared bias." Agreement is a weak positive predictor (rho 0.20–0.59); at agreement ≥0.8 on GPQA, 48% of those answers are wrong. | **Occupies E1's headline question**, on objective ground truth, at ~440× our sample count. |
| **arXiv:2606.19544** (Jun 2026), *Reliability without Validity* | 21 judges, 9 providers, ~541,000 judgments. Universal kappa deflation (33–41 pp on MT-Bench); judge rankings shift up to 14 positions across benchmarks. | The title is E1's hypothesis. |

Running E1 as a headline would be a rediscovery with a larger roster. Under
`five-gate-novelty-check` gate 5 this is a rename, not a finding, and it will be
claimed as replication or not at all.

A fourth relevant result, **arXiv:2506.07962** (ICML 2025, *Correlated Errors in
Large Language Models*, 350+ models), reports that more accurate models have
*more* correlated errors even across providers — directly relevant to E2 and
recorded here because it is a live alternative explanation for anything E2 finds.

## 3. Experiment 1, as it now stands

E1 still runs in full, because E2 consumes its verdicts. It is reported as:

- **an instrument** — per-judge accuracy, FP/FN rates and directional bias are
  E2's independent variables and must be measured for E2 to mean anything;
- **a replication check** — our per-pair phi is compared against 2605.29800's
  reported mean pairwise phi (≈0.391). Agreement with that value is reported as
  *consistency with published work on a different substrate*, and disagreement as
  a substrate difference to explain, in neither case as a discovery.

The hypotheses E1-P1, E1-P2a, E1-P2b and E1-S1 stay exactly as committed and
will be reported exactly as committed, including the predictions. They are simply
no longer the paper's claim to novelty.

**Substrate note, recorded pre-verdict.** The prior-art search warned that GSM8K
is saturated for frontier models, which would compress judge accuracy into the
band where the §1 algebraic floor bites hardest. The generation data already
shows this: **90.3% of API-generated GSM8K answers are correct versus 71.3% on
MBPP.** This is why the second domain was included, and it is now load-bearing
rather than a robustness extra. Domain-split reporting (§6.6) is mandatory.

## 4. Experiment 2, as it now stands — an adjudication, not a confirmation

The cell E2 occupies appears **unoccupied**: a meta-judge grading *another
judge's verdict* (not an answer), with ground truth withheld, with model family
as the manipulated variable, strictly at inference time with no training step.

A January 2026 survey of meta-judging (**arXiv:2601.17312**) names "shared model
biases" among the open challenges that "must be addressed to advance the next
generation of LLM evaluation methodologies" — that phrasing is from its abstract,
which we read. Two stronger statements originally attributed to this survey have
been **withdrawn** as unverified: a verbatim quote that is not in the abstract,
and an absence claim about its reference list, which we have not read. See
`CITATIONS.md`. The occupancy argument therefore rests on our own searches plus
that open-challenge framing, not on an unverified absence — and "appears
unoccupied" is stated as the search result it is, not as an established fact.

What makes the cell worth measuring is that **the two nearest published results
predict opposite signs**:

| Named prediction | Source | Predicts |
|---|---|---|
| **CROSS-FAMILY-BETTER** | arXiv:2512.02304 (37 models, 9 benchmarks, inference-time rejection sampling): "verification across model families is more effective than either self-verification or verification within the same family," with benefits decreasing as solver and verifier become more similar. | A different-family meta-judge catches more judge errors. |
| **IN-LINEAGE-BETTER** | arXiv:2607.06596 (Jul 2026, AI-control trusted monitoring): at a 1% audit budget an in-lineage monitor catches **41%** of attacks where an off-lineage monitor catches **19%**; interaction +0.172, 95% CI [+0.158, +0.185]. | A same-family meta-judge catches more. Caveat: that monitor is *fitted* on the target family's transcripts, so it may measure calibration transfer rather than zero-shot inheritance — a disanalogy we state rather than exploit. |

E2 is therefore reframed from "confirm that same-family stacking inherits bias"
to **"which of two competing published predictions holds when the overseer grades
a verdict rather than an answer, with no calibration and no ground truth?"**

**The author's original prediction is not revised.** It stays on record as
committed (same-vendor catches 10–25 pp fewer errors, concentrated on false
passes) and now sits alongside CROSS-FAMILY-BETTER, which agrees with it, and
IN-LINEAGE-BETTER, which contradicts it. Being wrong will be visible.

## 5. Correction to the cited premise (pre-registration §2)

The subliminal-learning citation is **withdrawn as a mechanistic parallel** and
retained only as motivation for the question, with its disanalogy stated in the
same breath.

- **arXiv:2507.14805** is real (Cloud, Le, Chua, Betley et al., 20 Jul 2025;
  verified). Its abstract, which we read, describes a "student" model **trained**
  on teacher-generated data, and states that "we do not observe the effect when
  the teacher and student have different base models". The mechanism is
  distillation. (A narrower claim about the paper's Theorem 1 requiring identical
  initialisation and a single gradient step came from the search and is **not
  relied on** — we did not read the body. See `CITATIONS.md`, note 1.)
- **E2 has no training step, no gradients, and no shared initialisation to
  exploit.** The mechanism that makes subliminal learning work is precisely what
  E2 removes. Citing it as support for an inference-time hypothesis would be an
  overreach.
- A 2026 result (**arXiv:2606.22019**) further contests even the training-time
  "only between models sharing a base" claim by identifying an
  initialisation-independent channel.
- The canonical version is now in *Nature*, and this **has since been verified
  independently** against the Crossref record for DOI `10.1038/s41586-026-10319-8`:
  Cloud, Le, Chua, Betley, Sztyber-Betley, **Mindermann**, Hilton, Marks & Evans,
  "Language models transmit behavioural traits through hidden signals in data",
  *Nature* **652**(8110):615–621, 16 April 2026. Note the changed title
  ("behavioural traits through" rather than "behavioral traits via"), and the
  added sixth author relative to the 2025 preprint. The reference list cites the
  Nature version; citing the preprint would signal we had not checked.

## 6. What does not change

Every commitment in the original document that governs honesty of measurement
stands unchanged and unweakened: the §1 algebra, the judge-level bootstrap and
permutation inference, the anti-conservativeness warning on naive pair-level
intervals, the generator/judge disjointness constraint, the frozen claim and
witness-admissibility rules in §6.1, the controls in §8, the power statement in
§7 including the expectation that E1-P2b is underpowered, and the §0 boundary.

No hypothesis has been deleted, softened, or reworded. One has been demoted, and
the reason is recorded above.

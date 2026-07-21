# Amendment 02: null interpretation, item-set specification, and power

**Date:** 2026-07-21. **Amends:** `PREREGISTRATION.md` (`4c4e389`) and
`PREREGISTRATION-AMENDMENT-01.md` (`bcaf085`).

**State of the data when this was written: NO PAIR STATISTIC EXISTS.** No kappa,
no phi, no excess agreement, no correlation, no lineage contrast has been
computed on the real judge set. The completeness gate has withheld every pair
analysis since it was added, and three judges are still collecting. What *is*
known is per-judge accuracy, drop rates, drop selectivity, inference
configuration, and the size and difficulty of the common item set — none of which
is a hypothesis statistic.

This amendment exists because the deflation bias established in commit `81973e8`
creates an interpretive asymmetry, and the rule for handling it must be fixed
before the numbers land. Written afterwards it would be reasoning from the
result, however sound the algebra.

---

## 1. The asymmetry

Selective dropping by `claude-sonnet-5` biases its accuracy upward, and that
propagates into the pair statistics through two channels — the algebraic one
(`∂/∂a [a·b + (1−a)(1−b)] = 2b − 1 > 0`) and range restriction (hard items are
where both judges err together, so dropping them removes the covariance-bearing
items). Both push `excess` and `phi` **toward zero**. Verified in simulation:
dropping the 16/600 equivalent moved phi by −0.019; dropping 200/600 moved it by
−0.111.

Consequently:

- **A positive result is trustworthy and understated.** The measured effect is a
  lower bound on the true one.
- **A null result is uninformative in a specific way.** It cannot distinguish
  *absent* error correlation from error correlation *masked by* the bias.

## 2. What a null on E1-P2a will and will not license — pre-committed

If the judge-level bootstrap CI on mean phi includes zero, the report will state
exactly this and nothing stronger:

> We did not detect positive mean error correlation. The design had ≥80% power to
> detect a mean phi of approximately [the value from §4] at this common-set size.
> The measurement is biased *against* detection by a known-signed amount whose
> magnitude on this data is not estimated. This bounds the **observed** error
> correlation; it does not bound the true one.

**A null explicitly will NOT license any of the following**, and these sentences
will not appear:

- "Judge errors are independent."
- "There is no error correlation between judges."
- "Judge panels aggregate independent evidence."
- "This contradicts arXiv:2605.29800" (or any other published positive finding).
- Any claim that the absence of a detected effect is evidence of absence.

A null will be reported as a **failure to detect under a measurement biased
against detection**, which is a weaker statement than a null under an unbiased
measurement, and it will be labelled as such in the abstract, not only in the
limitations.

## 3. Sensitivity analyses — pre-specified, and none of them may rescue a null

The following sensitivities **will be run and reported regardless of outcome**:

1. pairwise-complete instead of listwise-complete;
2. excluding `claude-sonnet-5` (the selectively-dropping judge) entirely;
3. restricting to judges with zero dropped items;
4. GSM8K alone and MBPP alone;
5. with and without the two deterministic judges.

**Pre-committed rule: a positive claim requires the PRIMARY specification
(listwise-complete, full admissible roster) to be positive.** If the primary is
null and a sensitivity is positive, that is reported as

> the result is **specification-dependent**; it does not hold under the
> pre-registered primary specification

and **not** as a positive finding. The sensitivity table will be shown in full so
a reader can see the disagreement, but the headline follows the primary.

The converse also binds: if the primary is positive and a sensitivity is null,
that is reported as specification-dependence too, in the same words, and the
headline is qualified accordingly.

## 4. No post-hoc bias argument may reinterpret a null

The deflation argument is already on the record (commit `81973e8`, and §1 above)
and **its permitted role is fixed here, before the result**:

- It **may** be cited to explain why a null is uninformative.
- It **may not** be used to assert, imply, or suggest that the true effect is
  positive despite a null. "The bias means the real value is probably higher" is
  a forbidden sentence.
- **No bias argument constructed after seeing a null may be used at all.** If a
  new mechanism is identified post-hoc, it is recorded in `DEVIATIONS.md` as an
  observation for future work and plays no part in interpreting this result.

The reason for the asymmetry is that a known-signed bias tells you the direction
of an error, not its size. Direction alone cannot convert "we did not detect it"
into "it is there".

## 5. Listwise-complete fixes comparability, NOT deflation

This must not be misread, so it is stated explicitly in both this amendment and
the report.

The listwise common set is the intersection of the items every judge scored. It
therefore **excludes every item that any judge declined** — and judges decline
disproportionately on hard items. The common set is consequently *easier* than
the full item set.

- **What listwise fixes:** comparability. Every pair is computed on the same
  items, so pairs no longer differ from one another in n or in difficulty, and
  cross-pair comparisons (the correlation, the lineage contrast) are no longer
  confounded by which judge happened to decline.
- **What listwise does NOT fix:** deflation. It applies the same range
  restriction *uniformly* instead of *per-pair*. Absolute magnitudes of `phi` and
  `excess` remain understated — **for every pair, not just the affected ones.**

In short, listwise **homogenises the bias; it does not remove it.** A reader must
not take the primary specification as having corrected for selective dropping.
Both facts are reported side by side.

## 6. Common-set size and the power consequence

Measured on the 16 judges collected so far (this will shrink slightly as the last
three land; final figures go in the report):

| set | n items | mean difficulty |
|---|---|---|
| all items | 600 | 0.168 |
| listwise common set | **558** | 0.163 |
| items excluded from the common set | 42 | **0.245** |

Per domain: GSM8K common 377 / 400; MBPP common 181 / 200. The excluded items are
about 1.5× as hard as the retained ones, which is the range restriction §5
describes, and it is modest at this drop volume.

**A correction to how this was very nearly computed.** Including the two
adversarial control judges in the intersection collapsed the common set to 377
and **deleted the entire MBPP domain**, because those controls are deliberately
GSM8K-only (their mis-prompt rule is arithmetic-specific). The intersection is
therefore taken over bona fide judges only, with control pairs intersected
against the common set individually. Had this not been caught, the primary
specification would have silently discarded the domain-shift check that
Amendment 01 made load-bearing.

### Does the pre-registered power still hold at the common-set n?

**Yes, and the binding constraint is not the item count.** Simulated power for
E1-P2a (judge-level bootstrap CI on mean phi excluding zero), k = 19 judges,
60 simulations per cell:

| n items | mean phi | power |
|---|---|---|
| 600 | 0.014 | 0.57 |
| 600 | 0.021 | 0.95 |
| 600 | 0.027 | 1.00 |
| 350 | 0.015 | 0.33 |
| 350 | 0.020 | 0.67 |
| 350 | 0.026 | 0.90 |
| 350 | 0.032 | 0.98 |

The 80%-power threshold is a mean phi of roughly **0.018 at n = 600** and
**0.024 at n = 350**. Power is close to flat in n across 200–600 and is governed
by judge-level degrees of freedom (k = 19), exactly as the original §7 warned:
the effective sample size is the number of judges, not the number of pairs or
items.

**Pre-committed power statements:**

- **Pooled (n ≈ 558):** ≥80% power for mean phi ≥ **0.02**. Power holds.
- **GSM8K alone (n ≈ 377):** ≥80% power for mean phi ≥ **0.024**. Power holds.
- **MBPP alone (n ≈ 181):** ≥80% power only for mean phi ≥ roughly **0.035**.
  The MBPP-only analysis is therefore **less sensitive**, and a null there will
  be reported as underpowered relative to the pooled analysis rather than as a
  domain difference. A *difference* between domains will not be claimed unless
  the pooled and GSM8K results are themselves consistent and the MBPP interval
  excludes the pooled point estimate.

For context, the nearest published measurement (arXiv:2605.29800) reports a mean
pairwise phi of ≈0.391 — more than an order of magnitude above every detection
threshold above. If the true effect is anywhere near published magnitudes, this
design detects it comfortably. That is what makes a null here genuinely
informative about *magnitude*, and it is also why a null would be surprising
enough to warrant reporting the deflation caveat prominently rather than
quietly.

## 7. What does not change

Every commitment in the original pre-registration and Amendment 01 stands. No
hypothesis has been added, removed, reworded, or re-signed. This amendment fixes
*interpretation rules* and *specification choices* only, and it is committed
before the first pair statistic exists.

---

*The two sections below were appended later the same day, still **before any pair
statistic existed** — the completeness gate was withholding all pair analyses and
three judges were still collecting.*

## 8. The MBPP underpower rule — both halves, pre-committed

§6 committed one half: a domain *difference* will not be claimed unless the MBPP
interval excludes the pooled point estimate. The other half is committed here.

**An MBPP null licenses nothing.** At n ≈ 181, MBPP alone reaches 80% power only
for a mean phi of roughly **0.035**. Failure to detect at that sensitivity is
failure to detect — it is not evidence of absence, and it is not evidence that
MBPP differs from GSM8K. This is the same asymmetry already committed for E1-P2a
in §2, applied to the domain split.

If MBPP comes back null, the report will say:

> The MBPP-only analysis did not detect positive mean error correlation. At
> n ≈ 181 this analysis had 80% power only for mean phi ≥ ~0.035, so it is
> substantially less sensitive than the pooled analysis. This is a failure to
> detect at low sensitivity and does not distinguish a genuine domain difference
> from insufficient power.

**Sentences that may NOT appear if MBPP is null:**

- "Error correlation is absent on code tasks."
- "The effect is specific to mathematical reasoning."
- "Judges fail independently on MBPP."
- "The finding does not generalise across domains." / "does not survive the
  domain shift."
- "MBPP contradicts the pooled result."
- Any framing in which an MBPP null *qualifies*, *limits*, or *undercuts* a
  positive pooled result, since a null at lower power cannot do that.

**No post-hoc reasoning about MBPP power may be introduced after seeing an MBPP
result.** The power figures above are fixed now. If the realised common-set n
differs from 181, the *pre-committed rule* is reapplied mechanically with the
realised n and the simulated power curve in §6 — the rule does not get renegotiated
in light of which way the result went.

The symmetric case is also fixed: if MBPP is **positive**, that is a positive
result at lower power and is reported as such, and it does not on its own
establish a domain difference either.

## 9. Design finding: power geometry (recorded for replicators)

This is independent of how this study turns out, and is cheap to state now.

Simulated power for E1-P2a — judge-level bootstrap CI on mean phi excluding zero,
k = 19 judges, 60 simulations per cell:

| n items | mean phi | power |
|---|---|---|
| 600 | 0.014 | 0.57 |
| 600 | 0.021 | 0.95 |
| 600 | 0.027 | 1.00 |
| 450 | 0.021 | ~0.95 |
| 350 | 0.020 | 0.67 |
| 350 | 0.026 | 0.90 |
| 200 | 0.041 | 0.98 |

**Power is nearly flat in item count across 200–600 and is governed by
judge-level degrees of freedom.** The 80% threshold moves only from mean phi
≈ 0.018 at n = 600 to ≈ 0.024 at n = 350 — a third of the items for a ~30% loss
of sensitivity.

The practical consequence for anyone replicating this design:

> **Additional items buy almost nothing. Additional judges buy the power.**

The reason is structural rather than incidental. Every pair statistic is a
function of only *k* underlying judges, so the effective sample size for
judge-level inference is *k*, not the C(k,2) pairs and not the items. Items
sharpen each individual pair estimate, but those estimates are already precise
enough at n ≈ 200 that item noise is not the binding term; the variance that
matters is between judges. This is the same fact the original pre-registration
§7 recorded when it raised the roster from 6 judges to 20 — at k = 6 the power to
detect r = 0.3 was 0.19 — but the flatness in *n* is the complementary half, and
it is the half that determines where a replication should spend its budget.

Concretely, for a fixed compute budget of judge-calls, a design with 20 judges ×
300 items will outperform one with 8 judges × 750 items for any judge-level
hypothesis, despite the second having more calls per judge and more total items.

**Caveat on scope.** This geometry applies to statistics whose unit of analysis
is the judge or the judge pair — mean error correlation, lineage contrasts,
agreement-vs-accuracy correlation. It does **not** apply to per-judge quantities
such as a single judge's accuracy or false-positive rate, where the item count is
exactly what sets the interval, and where n = 181 is meaningfully worse than
n = 600. Both kinds of statistic appear in this report and they have different
sample-size logic.

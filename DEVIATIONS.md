# Deviations from the pre-registration

Every departure from `PREREGISTRATION.md`, with its reason and — the part that
matters — **whether it was made before or after seeing data, and whether it could
have changed a hypothesis outcome**.

A deviation made before any relevant number existed cannot be outcome-motivated.
A deviation made after seeing data can be, so those get a harder justification
and are marked.

| # | Deviation | When | Could it flip a hypothesis? |
|---|---|---|---|
| D1 | E2 promoted to primary; E1 demoted to instrument + replication | before any judge verdict | No — no E1/E2 statistic existed |
| D2 | Subliminal-learning citation withdrawn as a mechanistic parallel | before any judge verdict | No |
| D3 | `gemini-2.0-flash-lite` replaced by `gemini-2.5-flash-lite` | before any judge verdict | No |
| D4 | Local generators dropped from the answer pool | before any judge verdict | No |
| D5 | Answer-selection rule changed to always-prefer-wrong | before any judge verdict | No |
| D6 | Semantic error taxonomy replaced by machine-derived proxies | before any generation | No |
| D7 | `exec-oracle` excluded from all pair analyses | **after seeing its accuracy** | **No — argued below** |

---

## D1 — E2 primary, E1 demoted (see `PREREGISTRATION-AMENDMENT-01.md`)

A prior-art search returned three verified 2026 papers occupying E1's question
(arXiv:2605.29800, 2607.08065, 2606.19544). E1 is now claimed as replication.
Written when answer-label rates were known but **no judge verdict existed**, so
no E1 or E2 hypothesis was evaluable. Full reasoning and citations in the
amendment.

## D2 — the cited premise

arXiv:2507.14805's abstract — which we read — describes a student model
**trained** on teacher-generated data, and reports no effect when teacher and
student have different base models. The mechanism is distillation; E2 has no
training step at all. Retained as motivation for the question, withdrawn as
support for the hypothesis. The canonical version is *Nature* 652(8110):615–621
(2026), verified via Crossref.

The sharper claim about the paper's Theorem 1 (identical initialisation plus a
single gradient step) came from the prior-art search and refers to the body,
which we have **not** read. It is **not relied on** — see `CITATIONS.md`, note 1.
The abstract alone carries the load-bearing point.

## D3 — retired model

`gemini-2.0-flash-lite` returned HTTP 404 ("no longer available") on all 600
items mid-run. Replaced with `gemini-2.5-flash-lite`. Model-level disjointness
from the judge roster is preserved. The 600 failed calls are recorded in the raw
data rather than deleted.

## D4 — local generators dropped

**Pre-registered:** six generators including `llama3` and `mistral-small3.1`.
**Actual:** the four API generators.

Measured cost was ~20 s/call, i.e. roughly 8 GPU-hours for both models, against a
ceiling gain of about 30% → 47% wrong labels. The same GPU is required by the six
local judges and four local meta-judges, which are the actual experiments and
cannot be substituted by an API model. With 179 negatives available (the prior
N=45 work had 4), the trade favoured spending GPU time on judging.

This is a deliberate trade under a deadline, not an oversight. Its cost is a
lower wrong-label share (29.8% rather than a possible ~47%), which widens the
confidence intervals on every false-positive rate. Reported, not hidden.

## D5 — answer-selection rule

**Pre-registered:** "stratified-sampled toward a target label balance near 50/50."
**Implemented first:** alternating preference, which requested a wrong answer on
only every other item and captured 111 of the 179 available — undershooting the
stated intent.
**Corrected to:** take a wrong answer wherever one exists, which attains the
pool's ceiling of 179.

Made before any judge verdict existed. The rule skews the generator mix on wrong
items toward the weaker generators, so the selected generator is recorded per
item and can be conditioned on.

## D6 — error taxonomy

**Pre-registered:** arithmetic slip / wrong method / right answer wrong reasoning
/ plausible-but-wrong.
**Delivered:** machine-derived proxies — relative-error magnitude for GSM8K
(NEAR_MISS vs FAR_OFF at a 10% threshold), execution failure mode for MBPP
(ASSERTION / EXCEPTION / TIMEOUT).

The semantic taxonomy requires reading the reasoning, which requires either
hand-annotation or a model label. A model label is precisely what this study
refuses to admit to its trusted base, and hand-annotating 179 items was not
affordable. The semantic taxonomy is reported as **NOT DONE** rather than
approximated and called done.

## D7 — `exec-oracle` excluded from pair analyses *(made after seeing data)*

**Pre-registered:** `exec-oracle` listed among the 20 judges, included because
deterministic judges span the low-accuracy end of the range.

**Observed:** accuracy exactly 1.000, FP rate 0.000, FN rate 0.000.

**Why it is excluded:** the oracle applies the *same function* that produced the
ground-truth labels. `extract_gsm8k_answer` and `run_tests` are what generated
the labels in the first place, so the oracle's agreement with truth is an
identity, not a measurement. Including it would place a tautologically perfect
judge into 18 of the 171 pairs and inflate every pooled statistic that averages
over pairs.

**Why this cannot be outcome-motivated.** The justification is structural and was
true a priori — the mistake was failing to notice it at pre-registration time,
not the exclusion itself. And the exclusion cannot flip any hypothesis in the
direction of interest:

- **E1-P1** hunts for pairs with *high agreement and low accuracy*. A judge with
  accuracy 1.000 raises every pair mean it enters, so it can only ever *suppress*
  witnesses, never create one. Removing it can add witnesses, not remove them —
  and it does not, because no pair containing it was near the threshold.
- **E1-P2a/P2b** use phi, which is already **undefined** for a judge with zero
  error variance. The implementation returned `phi_defined = False` for every
  oracle pair before this change, so those analyses were never affected.
- **E2** does not use the oracle at all; it is not a focal judge or a meta-judge.

The oracle's row is still printed in the per-judge table, with the reason stated
inline, so a reader can see the number and why it is not evidence. Its 1.000 is
also in-sample in a second sense already flagged in the base repository:
out-of-sample extraction error is very likely greater than zero.

### Where this argument stops working — the part that makes it auditable

The reasoning above is **not** a general licence to drop judges after seeing
their numbers, and it should not be reusable as one. It holds because of a
specific, checkable property of *this* judge, and it fails the moment that
property fails.

**The load-bearing condition:** `exec-oracle` sits at accuracy exactly 1.000, so
it is *incapable* of appearing in a low-accuracy pair. E1-P1 hunts for pairs with
high agreement and mean accuracy ≤ 0.75. A judge at 1.000 drags every pair mean
it enters upward by construction — the pair mean is `(1.000 + accB)/2 ≥ 0.5`, and
reaching ≤ 0.75 would require its partner to be at ≤ 0.50. So the oracle can only
ever *suppress* witnesses. Removing it is therefore an operation that can add
witnesses but cannot remove one, which is the opposite direction from the one
that would flatter the pre-registered prediction.

**What would invalidate it.** The same-sounding argument would be illegitimate
for any judge that could plausibly participate in a witness:

- Excluding a judge at, say, accuracy 0.62 would be indefensible on these
  grounds even with an equally tidy structural story attached, because such a
  judge is exactly the kind that *generates* E1-P1 witnesses. Removing it could
  delete a witness and flip the pre-registered outcome from CONFIRMED to NOT
  CONFIRMED, or the reverse.
- Excluding a judge whose accuracy is merely *high* (0.95, say) would also fail
  this test. "High" is not "1.000": a 0.95 judge paired with a 0.55 judge gives a
  pair mean of 0.75, which is exactly at the threshold. The argument depends on
  the boundary case being arithmetically unreachable, not on the judge being
  good.
- Excluding a judge for a reason that is *correlated with the outcome* — "it
  behaved strangely", "its verdicts look unreliable", "it disagreed with
  everything" — is never defensible post-hoc, however structural the
  justification sounds, because those are all descriptions of the result.

**The general rule this instance obeys:** a post-hoc exclusion is admissible only
when the excluded unit's possible contributions are bounded *away* from the
outcome of interest by arithmetic that can be checked independently of the data —
and when the direction of the bound is against the author's own prediction, not
in favour of it. Both hold here. Neither would hold for a judge that could have
been in a witness pair, and no future exclusion in this study will be justified
by pointing at D7.

---

## D8 — per-judge verdict storage after a lost-update race *(data-handling fix)*

Not a change to the design, but recorded because it briefly destroyed data.

API judges and local judges are deliberately run **concurrently** (different
hardware). Both processes loaded a single shared `data/agreement/verdicts.json`
at start and wrote it at the end, so the later writer silently clobbered the
earlier one's judges. This deleted 600 completed `hermes3-8b` verdicts.

**How it was caught:** the completeness gate added for exactly this purpose. The
local run's own log reported `hermes3-8b n=600 errors=0 unparsed=0` while the
report's gate listed `hermes3-8b` as missing. Two sources disagreeing about
whether a judge exists is what surfaced it; without the gate the run would have
proceeded with a silently absent judge.

**No model calls were lost.** The per-call disk cache is keyed by content hash
and was untouched, so re-running replayed every completed call from cache.

**Fix:** `evaltrust.agreement.store` writes one file per judge, making concurrent
writes safe by construction rather than by locking, and merges them at read time.

**Effect on results: none.** The verdicts are identical — they were re-loaded from
the same cached model responses. Recorded because "we lost data and recovered it"
belongs in the audit trail whether or not it changed a number.

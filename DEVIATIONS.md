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
| D8 | Per-judge verdict storage + blocking completeness gate, after a lost-update race and three silently-dead judges | after seeing partial data | No — nothing computed pre-fix survives; integrity verified, 0/7400 disagreements |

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

## D8 — coverage illusion in our own data collection *(worked instance)*

Not a design change. Recorded because this study is *about* oversight that fails
to notice what it does not check, and the data collection reproduced that failure
first-person. It is worth writing down precisely because nothing was hunting it.

### What the defect was

Two defects, found together, with the same shape.

**(a) A lost-update race.** API judges and local judges are deliberately run
concurrently on different hardware. Both processes loaded a single shared
`data/agreement/verdicts.json` at start and rewrote it whole at the end, so the
later writer silently clobbered the earlier one's judges. This destroyed 600
completed `hermes3-8b` verdicts.

**(b) Three judges failing completely, under a "done" banner.** The API judge run
printed `API_JUDGES_DONE` while `claude-opus-4-8`, `claude-sonnet-5` and
`gemini-2.5-pro` had each returned **600 errors and 600 unparsed verdicts** —
every single call. Causes: Anthropic now rejects `temperature` for the newer
models (`"temperature is deprecated for this model"`), and `gemini-2.5-pro`
refuses `thinkingBudget: 0` (`"This model only works in thinking mode"`).
A fourth, `gpt-4.1`, lost 29 calls to a 30k-TPM rate limit that exhausted the
retry budget.

### How each was actually found — both by accident

This matters more than the defects. Neither was caught by anything designed to
catch it, and saying "we caught it" would be the weaker and less honest record.

- **The race (600 lost `hermes3-8b` verdicts)** was caught by the completeness
  gate — which had been added for an *unrelated* reason, to stop partial pair
  statistics being computed while judges were still running. It found the race
  incidentally, on its first execution. Nothing was hunting for lost data.
- **The three judges failing on every call** was caught only because the run was
  **manually inspected on instruction**, despite the process printing
  `API_JUDGES_DONE` and exiting 0. Had that inspection not been requested, the
  next step would have been to proceed on the strength of the completion banner.

Two accidents, one shared root cause, worth naming once:

> **A completion signal reported that the loop exited. Nothing verified what it
> exited with.**

Every surface that said "done" was reporting control flow, not content. The
process finished, therefore the data was assumed present; the log reached
`600/600`, therefore the verdicts were assumed usable. Neither inference holds,
and nothing in the pipeline was positioned to test either one.

The check that would have caught **both** by design is a single blocking
assertion on *usable* output — not on exit status, not on row count, not on the
absence of raised errors. That check now exists, is tested against the real
pre-repair snapshot, and is described below.

### Instance (c) — controls leaking into "all judges", and why it is the worst

Same root cause, third surface. A **category label carrying an unstated
assumption**: `ALL_JUDGE_NAMES` meant "everything in the roster", and nothing in
the pipeline distinguished a *bona fide judge* from an *instrument control*. The
two adversarial controls are deliberately mis-prompted and deliberately
GSM8K-only (their rule is arithmetic-specific), so "all judges" quietly meant
"all judges scoring both domains" wherever an intersection was taken.

Found in the listwise common-set intersection: including the controls collapsed
the common set from **558 to 377** and removed every MBPP item.

**Why this instance is worse than the other two.** The first two announced
themselves the moment anyone looked — a judge with zero usable verdicts, a
process that printed `DONE` over 600 errors. This one produces **no error, no
empty result, and no missing column**. A pooled analysis over a silently
GSM8K-only common set returns a full set of numbers with correct-looking
intervals. The MBPP arm would simply not have existed, and nothing downstream
would have said so.

The consequence is worse than a wrong number: **the domain-shift check that
Amendment 01 made load-bearing would have been reported as run when it had not
been.** Amendment 01 demoted E1 to a replication precisely because GSM8K
saturation compresses judge accuracy into the band where the algebraic floor
binds hardest, and MBPP was the answer to that. Reporting a domain-shift
robustness result computed on one domain is not a measurement error; it is a
false claim about what was measured.

**Audit of every other site that partitions over judges.** Two more
contaminations were found, both real:

| computation | contaminated? | effect |
|---|---|---|
| listwise common-set intersection | **yes** | domain deleted (above) |
| `missingness` item-difficulty denominator | **yes** | a control is wrong by construction, so it inflated measured difficulty exactly where its bad rule misfires — a systematic distortion, not noise |
| `e1_p2a` judge-level bootstrap | **yes** | resampled a judge list including controls, which contribute no admissible pairs, silently shrinking the effective resample |
| `e1_p2b`, `e1_s1`, `e1_p1` | no | already filtered through `admissible()` |
| completeness gate | no | expects the bona fide roster only |
| per-judge accuracy / FP / FN / bias | no | per-judge, no cross-judge pooling; controls are shown but labelled |
| `judge_configs` | no | per-judge, labelled |

**Was any already-reported figure computed on a contaminated set? Yes — the
missingness difficulty figures. Recomputed, conclusions unchanged:**

| judge | dropped difficulty | retained difficulty | p | assessment |
|---|---|---|---|---|
| `claude-sonnet-5` | 0.3833 → **0.3782** | 0.1769 → **0.1547** | 0.0030 → **0.0018** | still MATERIAL AND SELECTIVE |
| `gpt-4.1` | 0.1605 → **0.1418** | 0.1796 → **0.1574** | 0.743 → **0.758** | still no skew |
| `claude-opus-4-8` | 0.4667 → **0.4667** | 0.1824 → **0.1605** | 0.138 → **0.139** | still negligible |

Magnitudes moved by ~0.02 on retained difficulty; **no conclusion changed**, and
the selective-dropping finding is marginally strengthened rather than weakened.
No pair statistic was affected, because none has been computed.

**Structural fix, not per-call-site.** `Model` now carries a `kind` field
(`bona_fide` | `control`), the controls are first-class roster entries rather
than ad-hoc tuples in a script, and `is_control()` **fails closed** — an
unrecognised scorer is treated as a control and excluded, so adding a scorer
without classifying it cannot silently admit it to a bona-fide-only computation.
Three regression tests fail if a control reappears in one: typed-not-name-matched
classification, item difficulty excluding controls, and the listwise
intersection preserving both domains.

### Why this is coverage illusion, not just a bug

In both cases the pipeline **looked complete**. Every process exited 0. The
generation logs scrolled to `600/600`. A banner said `DONE`. Nothing anywhere
reported a problem, because *no check asked the question*: the run was verified
against "did anything raise an error I chose to surface", not against "is every
judge I intend to analyse actually present with usable verdicts".

Absence of errors was standing in for presence of data. Those are different
propositions, and only one of them was being tested.

The three dead judges are the sharper instance. There *was* a signal — the
per-judge health table printed `<-- CHECK` next to each — but a printed warning
in a log is a monitor, not a control. Nothing was in series with the analysis;
nothing made the warning blocking. It would have scrolled past.

### What would have happened without the gate

The completeness gate was added for an unrelated reason (to stop partial pair
statistics being computed while judges were still running). It found both defects
incidentally, on its first run.

Had it not existed, the study would have proceeded to analysis on a judge set
silently missing **four of nineteen judges** — `hermes3-8b` erased by the race,
and `claude-opus-4-8`, `claude-sonnet-5`, `gemini-2.5-pro` never collected. The
consequences would have been systematic rather than random:

- **Every pair statistic affected.** 19 judges give 171 pairs; 15 give 105. Some
  66 pairs — 39% of the intended design — would simply have been absent, and
  nothing in the output would have indicated it.
- **The loss is not a random subset.** The three dead API judges are the
  *frontier* tier. Their absence would have truncated the roster's accuracy range
  from the top, which is precisely the range that determines how hard the
  algebraic floor binds (§1). The measured `corr(kappa, accuracy)` would have
  been computed over a narrower band without that being visible.
- **E1-P2b would have lost contrast.** Two of the three missing API judges are
  Anthropic, which would have gutted the within-vendor cell of the lineage
  comparison that was already pre-registered as underpowered.
- **E2's roster would have been quietly wrong.** `hermes3-8b` is a *focal judge*
  in Experiment 2. Its absence would have removed one of only six focal judges,
  and one of only three with verifiable open-weight lineage.
- **Nothing would have flagged any of it.** The report would have rendered
  cleanly, with confident numbers and correct-looking intervals, over a design
  that had lost 39% of its pairs.

That is the failure mode this study measures, occurring inside the instrument
that measures it. The numbers would not have looked wrong. They would have looked
fine.

### What actually detects it

Not "no errors were raised". Two things, and both are structural:

1. **Per-judge files** (`evaltrust.agreement.store`) — concurrent writes become
   safe by construction rather than by locking or by luck.
2. **An explicit completeness assertion** that is *blocking*, not advisory:
   `build_report.py` refuses to compute any pair statistic until every expected
   judge has ≥500 **usable** verdicts, and prints per-judge rows / usable /
   errors / unparsed with the shortfall marked. A judge cannot be silently
   absent, because the analysis will not run without it.

   The load-bearing word is **usable**, and it is not a detail. A row-count check
   asks "did this judge produce 600 rows?" — and `claude-opus-4-8` and
   `claude-sonnet-5` each produced exactly 600 rows, every one an API error. A
   count-based gate passes both. The gate therefore counts only rows that are
   both `ok` (the call returned) and `parsed` (it yielded a verdict of the
   expected form).

   **Verified against the real pre-repair snapshot**, not argued:

   ```
   completeness_check(verdicts.legacy.json)  ->  complete = False
     claude-opus-4-8   rows=600  usable=0  errors=600  unparsed=600
     claude-sonnet-5   rows=600  usable=0  errors=600  unparsed=600
     gemini-2.5-pro    rows=400  usable=0  errors=400  unparsed=400

   naive ROW-COUNT gate would flag:  9 judges
   usable-count gate flags:         11 judges
   caught ONLY by the usable check:  claude-opus-4-8, claude-sonnet-5
   ```

   So two of the three dead judges were invisible to a row-count check and are
   caught only because usability is what is counted.

   **This is why "we added a completeness gate" is not, by itself, an adequate
   remedy — and it is the transferable part of this entry.** The obvious gate to
   write is a count: *did every judge produce the expected number of rows?* That
   gate would have reported a complete, healthy run for `claude-opus-4-8` and
   `claude-sonnet-5`, both of which produced exactly the expected 600 rows and
   zero usable verdicts. A completeness check inherits the same blindness as the
   completion banner it replaces unless it asserts on the **content** of what was
   produced rather than the **fact** that something was produced. Anyone adopting
   this pattern should assume their first version of the check is count-based and
   therefore blind to precisely the failure that motivated writing it.

   Three regression tests lock
   this in (`tests/test_agreement.py`): a synthetic all-errors judge, a synthetic
   all-unparsed judge, and the real historical snapshot.

The general lesson, in the terms this repository already uses: a monitor that
prints a warning is not a control. To bind, the check has to sit **in series**
with the thing it protects.

### Was any earlier result computed on affected data?

**Answer: yes, results were computed on an incomplete judge set — but no reported
number was computed on data corrupted by the race, and none survives.**

Precisely:

- **Data integrity, verified rather than assumed.** The legacy pre-fix file and
  the recovered per-judge files were compared key by key: **7,400 keys present in
  both, 0 disagreements** on either verdict or parse status. The per-call cache
  is content-hash keyed and was never touched, so every recovered verdict is the
  same stored model response. The race caused **omission, not corruption**.
- **What was computed early.** Three partial report builds ran before the gate
  existed, over 3 of 19 judges (`exec-oracle`, `claude-sonnet-4-6`, `substring`).
  They produced: a per-judge table, `phi = 0.380` from a **single** pair,
  `corr(kappa, mean accuracy) = 0.841` over 3 pairs, and an E1-P1 verdict of NOT
  CONFIRMED over 3 pairs. The `phi = 0.380` figure was reported in conversation
  and characterised too favourably as the consistency check "behaving"; that
  characterisation was wrong and has been retracted, and the report now
  mechanically labels any such comparison `NOT YET INFORMATIVE` below 50 pairs.
- **Were those three judges affected?** No. `hermes3-8b` — the judge the race
  erased — was not among them, so it entered none of those computations.
  `claude-sonnet-4-6` returned 0 errors and 0 unparsed. `substring` and
  `exec-oracle` are deterministic functions over committed data. So the early
  numbers were **premature, not corrupted**.
- **Recompute status.** Nothing needs recomputing, because nothing computed
  before the fix survives into the analysis: every one of those figures is
  superseded, the gate now makes recomputing them impossible until the roster is
  complete, and the final report is built from scratch from the merged per-judge
  files. No number in the published report will have been computed before the
  fix.

---

## Close-out check: control-exclusion provenance (verdict: PRE-DATA)

The E1-P2a headline (mean phi 0.567) excludes the two adversarial control judges.
This was audited at close-out to establish whether that exclusion predates data.

**Verdict: pre-data, by construction, not a post-hoc choice.**

- The pre-registration (commit 4c4e389, before any judge verdict) defines the
  per-pair metric in §5 over the judge roster, and introduces the two adversarial
  controls separately in §8.4 as instruments that are "not evidence" and
  "inadmissible". They were never members of the evidence roster.
- The roster is 20 judges; C(20,2) = 190, the figure §5 states. The controls are
  additional §8.4 instruments outside that count. In code, `CONTROLS` is a
  separate tuple from `JUDGES`, and `adv-ctrl-*` is not in `JUDGES`.
- The report's headline is 171 pairs = C(19,2) = the 20-judge roster minus the
  tautological execution oracle (D7, separately provenanced). Controls were never
  in the headline.

**What did move this session, and it was not the headline.** The robustness probe
`probe_phi_mechanism.py` initially printed 0.477 as its own top-line, because the
probe iterated all pairs including controls. That was a probe display
inconsistency, fixed so the probe matches the report's admissible 0.567. The
report's E1-P2a always excluded controls via `admissible()`.

**Transparency action taken anyway.** Even though the exclusion is pre-data, the
all-pairs figure (0.477 over 210 pairs, controls included) is now stated in the
writeup as a footnote and backed by report fields `mean_phi_incl_controls` /
`n_pairs_incl_controls`, so the exclusion is visible rather than silent. The
number that moves under the alternative specification is on the page next to the
one that does not.

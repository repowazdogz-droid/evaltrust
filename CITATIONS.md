# Citation verification record

Every source relied on by this study, and **how it was checked**. A reader should
not have to guess which references were verified and which were taken on trust.

## Why this file exists

The prior-art search for this study was run by a subagent, which **self-reported
that one of its own sub-sweeps had fabricated citations, author names and effect
sizes**, including arXiv IDs it never fetched. That output was discarded. It also
means every remaining citation had to be treated as a *lead*, not a source.

Confabulated references are syntactically perfect — well-formed identifiers,
plausible titles, real author names attached to papers those authors never wrote.
There is no visual tell. So every identifier below was resolved against an
authoritative registry, and the load-bearing ones had their primary records read.

**Existence and content are two separate checks**, and most citation errors
survive the first. The tables below keep them apart. Verification was performed
by fetching from the arXiv API, the Crossref API, and DBLP directly — not from a
search-result snippet or any model's paraphrase.

## Legend

| Level | Means |
|---|---|
| **E** | Existence verified: identifier resolves; title, authors and date match what we cite. |
| **C** | Content verified: the primary record was read and it states the specific thing we rely on. |
| **C-partial** | Abstract read and it supports our claim; a narrower sub-claim about the body was **not** read. |
| **not read** | Existence only. Any content claim rests on a secondary report and is flagged in text. |

---

## Load-bearing citations — existence and content both verified

Registry: arXiv API (`export.arxiv.org/api/query`), abstract read in full.

| Work | ID | E | C | What we rely on it for |
|---|---|---|---|---|
| Kohli, *Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM Evaluation Panels* | arXiv:2605.29800 | ✓ | ✓ | E1 is occupied; judges "make the same mistakes on the same items"; panel ≈ 2 independent votes; 8–22 pp short of independent voting |
| Ding, *When LLMs Agree, Are They Right?* | arXiv:2607.08065 | ✓ | ✓ | E1 is occupied on machine-checkable ground truth; "agreement is not accuracy"; weak positive predictor; 265,000 samples |
| Norman, Rivera & Hughes, *Reliability without Validity* | arXiv:2606.19544 | ✓ | ✓ | E1 is occupied; 21 judges, ~541,000 judgments; kappa deflation 33–41 pp |
| Lu, Teehan, Jin & Ren, *When Does Verification Pay Off?* | arXiv:2512.02304 | ✓ | ✓ | **CROSS-FAMILY-BETTER** prediction; 37 models; "verification across model families is more effective than either self-verification or verification within the same family" |
| Pinto, *Calibration-Family Overfit* | arXiv:2607.06596 | ✓ | ✓ | **IN-LINEAGE-BETTER** prediction; in-lineage 41% vs off-lineage 19% at 1% audit budget; interaction +0.172 [+0.158, +0.185] |
| Kim, Garg, Peng & Garg, *Correlated Errors in Large Language Models* | arXiv:2506.07962 | ✓ | ✓ | Alternative explanation for E2: "larger and more accurate models have highly correlated errors, even with distinct architectures and providers"; models agree 60% of the time when both err |
| Cloud, Le, Chua, Betley et al., *Subliminal Learning* | arXiv:2507.14805 | ✓ | C-partial | That the mechanism is **training-time distillation**, and that the effect is absent across different base models. See note 1. |
| Madl, *Channel Location Constrains the Auditability of Subliminal Learning* | arXiv:2606.22019 | ✓ | ✓ | That an **initialization-independent** channel exists, contesting the strong base-model-dependence reading. Still a distillation result. |
| Cobbe et al., *Training Verifiers to Solve Math Word Problems* (GSM8K) | arXiv:2110.14168 | ✓ | ✓ | Item source and objective integer key |
| Austin et al., *Program Synthesis with Large Language Models* (MBPP) | arXiv:2108.07732 | ✓ | ✓ | Item source and unit-test ground truth |

Registry: Crossref API.

| Work | DOI | E | C | Used for |
|---|---|---|---|---|
| Cloud, Le, Chua, Betley, Sztyber-Betley, **Mindermann**, Hilton, Marks & Evans, *Language models transmit behavioural traits through hidden signals in data*, **Nature 652(8110):615–621**, 16 Apr 2026 | `10.1038/s41586-026-10319-8` | ✓ | ✓ (record) | The canonical version of the subliminal-learning result. Title changed and a sixth author added relative to the preprint — we cite this version, not arXiv:2507.14805 |

---

## Existence verified, content NOT read — claims softened accordingly

These resolve to real documents, but we have **not read their bodies**, so we do
not assert what they contain beyond the catalogue record. Where the writeup
mentions them, it says only what this level of checking supports.

| Work | Identifier | Registry | Status |
|---|---|---|---|
| Margineantu & Dietterich, *Pruning Adaptive Boosting*, ICML 1997 | DBLP `conf/icml/MargineantuD97` | DBLP | **E only.** Not in Crossref. The attribution of the *kappa-error diagram* to this paper comes from a secondary report and is **not independently verified**; the writeup attributes it as "reported to originate with". |
| Kuncheva, *A Bound on Kappa-Error Diagrams for Analysis of Classifier Ensembles*, IEEE TKDE 25(3):494–501, 2013 | `10.1109/TKDE.2011.234` | Crossref | **E only** — paywalled, body not obtained. The title alone establishes that a bound on kappa-error diagrams exists in the literature; the *specific form* of that bound is not verified and is not relied on. Our own floor derivation is independent and is proved in-repo. |
| Kuncheva & Whitaker, *Measures of Diversity in Classifier Ensembles and Their Relationship with the Ensemble Accuracy*, Machine Learning 51(2):181–207, 2003 | `10.1023/A:1022859003006` | Crossref | **E only.** Cited as background, no content claim made. |
| Delgado & Tibau, *Why Cohen's Kappa should be avoided as performance measure in classification*, PLOS ONE 14(9):e0222916 | `10.1371/journal.pone.0222916` | Crossref | **E only.** Cited as background, no content claim made. |

---

## Claims from the search agent that we did NOT adopt

Recorded because a discarded claim is part of the audit trail.

1. **A verbatim quote attributed to arXiv:2601.17312** — the meta-judging survey
   — to the effect that meta-judging "mostly checks internal consistency rather
   than truth" because stacked models "share similar biases". **We read the
   abstract; that sentence is not in it.** The abstract does list "shared model
   biases" among remaining challenges, which supports the *gist* but not the
   quotation. The quote is therefore **not used anywhere**, and the survey is
   cited only for what its abstract states.

2. **An absence claim about the same survey** — that it "cites no empirical study
   measuring meta-judge bias inheritance by family". This is a claim about the
   survey's reference list, which we have not read. It was originally used to
   argue that E2's cell is unoccupied. **It has been downgraded**: the occupancy
   argument now rests on our own searches, and the survey's own abstract naming
   "shared model biases" as an *open challenge*, not on an unverified absence.

3. Several further IDs surfaced by the search (arXiv:2505.19477, 2404.13076,
   2502.01534, 2603.04582) had their **existence verified** via the arXiv API
   (title, authors, date all matched) but their **content was not read**. They
   are not relied on for any claim in this study and are not cited in the
   writeup.

---

## Notes

**Note 1 — arXiv:2507.14805 content scope.** We read the abstract, which states
plainly that a "student" model is *trained* on teacher-generated data, and that
"we do not observe the effect when the teacher and student have different base
models". That is sufficient for our load-bearing use: the result is a
**training-time distillation** phenomenon, and our Experiment 2 has no training
step at all. A narrower claim reported by the search agent — that the paper's
Theorem 1 requires *identical parameter initialisation and a single
gradient-descent step* — is a statement about the body, which we have **not
read**. It is not relied on. The abstract's own "under certain conditions" is
what we cite.

**What this record does not establish.** Verifying a citation confirms that the
source exists and states what we say it states. It does **not** establish that
the source's claim is true, that its study was well conducted, or that its result
replicates. Provenance is not endorsement. Nor does this record certify that the
literature search was complete — it says what we found and checked, not what we
missed.

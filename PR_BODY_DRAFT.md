## Agreement and accuracy: two pre-registered LLM-as-judge experiments

Adds a complete pre-registered study to the EvalTrust harness. 27 commits, all
on this branch; `master` is untouched.

### What it establishes

- **Judge errors are strongly correlated** (mean phi 0.567, 95% CI [0.483, 0.638]
  judge-clustered, 171/171 pairs positive). High agreement did not admit low
  accuracy on this roster, so agreement overstates *independence*, not accuracy.
  Replicates Kohli (arXiv:2605.29800) and Ding (arXiv:2607.08065) on a
  machine-checkable substrate; claimed as replication, not discovery.
- **Stacked oversight inherits the bias it should catch**: a meta-judge sharing a
  vendor with the judge it grades catches 10 percentage points fewer of that
  judge's false passes (−0.102, CI [−0.151, −0.051], p 0.0107). Self-grading is
  the extreme. The mechanism (agreeableness vs selective failure) is reported as
  open.

### How to trust it

- **Pre-registration predates the data it governs.** [`PREREGISTRATION.md`] +
  [amendment 01] (before any judge verdict) + [amendment 02] (before any pair
  statistic). Every departure with its timing relative to seeing data is in
  [`DEVIATIONS.md`], including the two made after seeing data (D7, D8) with the
  argument for why neither is outcome-motivated.
- **Every writeup number is machine-checked against the report**
  (`scripts/agreement/sweep_writeup.py`, 69 mapped figures, 0 residuals).
- **Every citation's existence and content were verified** against arXiv/Crossref/DBLP
  directly, after a prior-art subagent was caught fabricating references
  ([`CITATIONS.md`]).
- **Reproduces from a clean clone** with no install and no network: the committed
  raw outputs and per-call inference cache rebuild every number byte-identically.
- 23 tests, including the instrument controls that make a null interpretable.

### Close-out checks (all pass)

1. Stale-figure sweep: caught and fixed 3 stale figures (headroom normalisation
   was not pipeline-backed; two reseeded p-values). Now PASS.
2. Control-exclusion provenance: PRE-DATA. Controls are a separate roster, never
   in the headline; the all-pairs figure (0.477) is a writeup footnote for
   transparency.
3. Clustered CIs: both reported intervals cluster at the correct unit (judge for
   E1, meta-judge for E2); neither crosses zero. `check_clustering.py` shows the
   E1 clustered interval is 3.7x wider than the naive pair-level one.

### Boundaries

Not a capability benchmark. Ground truth is a machine key, not human-labelled.
"Shares a base model" is verifiable only for the open-weight judges. E2's
mechanism is open.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

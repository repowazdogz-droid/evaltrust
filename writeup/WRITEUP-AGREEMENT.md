# When judges agree, are they independent? And who should check the checker?

Two pre-registered experiments on LLM-as-judge reliability, run on the EvalTrust
harness. The first asks whether agreement between judges tells you they are
accurate. The second asks whether a meta-judge that grades another judge's
verdict does better or worse when the two share a vendor. Every number below
recomputes from committed raw model outputs with no model access, under
`scripts/agreement/build_report.py`.

The headline: on this corpus, high agreement did not admit low accuracy, but the
judges' errors are strongly correlated (mean phi 0.567), so agreement overstates
independence rather than accuracy. And a meta-judge sharing a vendor with the
judge it checks catches significantly fewer of that judge's errors than a
different-vendor meta-judge does.

## What this does not establish

Stated first, because the boundary is the part most easily lost.

This is not a capability benchmark. Every number is a fact about 600 specific
items, the answers four generator models produced on them, and 21 judge
checkpoints on the dates they ran. Nothing here licenses a claim about any
model's general ability or about LLM judges as a class.

"Shares a base model" is not verifiable for closed models. For the Anthropic,
OpenAI, and Google judges the exposure variable is declared vendor, a label
standing in for an unobservable. Only for the local open-weight judges (Qwen3,
Qwen2.5, Llama 3, Gemma 3) is shared lineage a checkable fact, and those are
reported separately.

The judged property is narrow by construction. Judges were asked one thing:
whether the final answer is correct against an objective key, not whether the
reasoning is valid. A right answer reached by wrong reasoning is ground-truth
correct here, so a judge that fails such an item is scored as a false negative.

Experiment 1 is a replication, not a discovery. Its question was occupied before
these data were collected, by three 2026 papers whose identifiers and abstracts
were fetched and read directly, not taken from a search summary: Kohli
(arXiv:2605.29800) measured correlated judge errors across a nine-judge panel;
Ding (arXiv:2607.08065) tested agreement against machine-checkable ground truth
over 265,000 samples; Norman, Rivera and Hughes (arXiv:2606.19544) evaluated 21
judges under the title *Reliability without Validity*. The classical form, the
kappa-error diagram, is Margineantu and Dietterich (ICML 1997). We claim no
novelty for Experiment 1 and report it as an instrument and a consistency check.
Full provenance is in `CITATIONS.md`.

The cross-vendor comparison is associational. Higher within-vendor error
correlation is consistent with shared pretraining, shared RLHF conventions,
shared tokenization, or shared prompt sensitivity, and this design cannot
separate them.

## The trusted base

Items: 600, with objective machine-checkable ground truth and no model in the
labelling path. 400 are GSM8K test problems (Cobbe et al., arXiv:2110.14168),
graded against the dataset's integer key by a committed regex. 200 are MBPP
problems (Austin et al., arXiv:2108.07732), graded by executing the candidate
program against the committed test list in a subprocess. One MBPP item was
excluded because its own reference solution failed its own tests; exclusions are
counted, not dropped silently. A second domain is included because GSM8K is
saturated for frontier models, which compresses judge accuracy into the band
where an algebraic floor (below) binds hardest.

Answers: four API generator models at temperature 0.7 produced a candidate pool;
one answer per item was selected deterministically, preferring a wrong answer
wherever one existed, to move the set toward label balance. The result is 421
correct and 179 wrong (GSM8K 306/94, MBPP 115/85). The generator set and the
judge set are disjoint at model level, enforced in code and asserted in the test
suite, so no judge grades an answer it produced.

Judges: 19 bona fide scorers (four Anthropic, five OpenAI, three Google, six
open-weight local, plus a substring matcher and an execution oracle), and two
deliberately mis-prompted control judges that are inadmissible as evidence and
serve only to check that the analysis can see a planted failure. Exact model
versions and the inference configuration actually used are recorded per judge.
Several providers overrode the requested settings: newer Anthropic models reject
a temperature parameter, and gemini-2.5-pro cannot disable its thinking mode.
Those deviations are recorded rather than assumed, and inference configuration is
a named confound: a cross-judge comparison varies model and configuration
together.

## The algebra that shaped the design

One result is analytic, and it determined what the experiment could measure. For
binary verdicts against binary truth, two judges that are both wrong on an item
must agree on it, because only one wrong label exists. Writing a and b for the
two judges' accuracies:

    P_agree >= a + b - 1 = 2*(mean accuracy) - 1

The floor is exact, not approximate (minimum slack 0.0000 over 20,000 simulated
pairs). So in a high-accuracy regime, agreement must rise with accuracy, and a
raw correlation between kappa and accuracy is partly forced. Cohen's kappa does
not escape this; its chance correction addresses marginal prevalence, not the
accuracy-induced floor. Subtracting the agreement predicted by the two accuracies
under independent errors leaves an exact identity:

    excess = P_agree - [a*b + (1-a)(1-b)] = 2*Cov(a, b)

Excess agreement is the judges' error correlation, and it is not constrained by
accuracy. This is the quantity worth measuring, and it is what the primary
analyses target. The full derivation and pre-registration predate any judge
verdict; the commit history is the timestamp.

## Experiment 1 results

19 judges, 171 admissible pairs, computed on the 540 items every judge scored
(listwise-complete). Confidence intervals come from a judge-level bootstrap
(resample the 19 judges with replacement, recompute the statistic over the pairs
within each resample) because the 171 pairs are functions of only 19 judges. A
naive bootstrap that resamples the 171 pairs as if independent gives [0.545,
0.588] for mean phi; the judge-clustered interval reported below is [0.483,
0.638], 3.7 times wider, and it is the one used throughout. The clustering is
over 19 judges, which is a small number of clusters, so the interval is honest
about the dependence but its own coverage is approximate; the reported effect
sits far enough from zero (lower bound 0.483) that the conclusion does not rest
on exact coverage. `scripts/agreement/check_clustering.py` computes both.

Error correlation is strong and universal. Mean phi is 0.567, 95% CI [0.483,
0.638], and all 171 of 171 pairs have phi above zero (range 0.077 to 0.895). The
pre-registered prediction was 0.15 to 0.35, so the author underestimated the
effect. Two judges (claude-sonnet-5 and gemini-2.5-pro) selectively declined on
hard items, which biases their accuracy upward, and that bias propagates into
every pair they enter with a known sign that pushes error correlation toward
zero. The measured phi is therefore a lower bound: a positive finding survives
the bias rather than being produced by it.

The headline excludes the two adversarial control judges by pre-registered
construction, not by a choice made after seeing the number. The pre-registration
(§5) defines the per-pair metric over the bona fide judge roster; the controls
are separate §8.4 instruments, introduced before any data as deliberately
mis-prompted and explicitly not evidence. For the record, including them drags
the mean to 0.477 over 210 pairs, because a sabotaged judge disagrees with
everyone; that number is the wrong one for the same reason the controls exist,
and it is reported here so the exclusion is visible rather than silent.

The algebra holds. The raw correlation between kappa and mean accuracy is 0.824.
The correlation between excess agreement and mean accuracy is 0.077. Removing the
accuracy-determined component collapses the apparent relationship almost
entirely, which is the point: most of "agreement tracks accuracy" is arithmetic,
and the part that is free carries almost no accuracy signal.

Agreement did not admit low accuracy on this roster. 18 pairs reach kappa above
0.80; none has mean accuracy at or below 0.75, and the lowest is 0.881. The
pre-registered counterexample hunt is therefore not confirmed, and the author's
prediction was wrong. This is a null with a working instrument, not an absence of
measurement: the planted control pair (two judges given the same subtly wrong
grading rule) was detected as high-agreement and low-accuracy exactly as
designed.

Lineage structure is directional but underpowered, as pre-registered.
Within-vendor pairs have mean phi 0.610 against 0.560 across vendors, a difference
of 0.051 (permutation p 0.103). For the open-weight judges where base lineage is
verifiable, within-base is 0.708 against 0.633, a difference of 0.074 (p 0.144).
Both differences fall inside the predicted range, but the comparison has few
lineages, so this is underpowered to detect, not evidence of no effect.

The domain shift holds. Mean phi is 0.434 on GSM8K alone [0.328, 0.523] and 0.692
on MBPP alone [0.645, 0.736]. Both are strongly positive with intervals far from
zero. The pairwise-complete sensitivity specification agrees with listwise on
every conclusion (phi 0.538 against 0.567; kappa-accuracy correlation 0.829
against 0.824; the counterexample hunt not confirmed under both).

One robustness check on the clean phi result, because 171 of 171 positive is the
kind of tidy number that should be interrogated. Most judges here are lenient (18
of 19 have a positive bias toward passing), and two lenient judges agree on wrong
answers often, so some of phi could be shared bias direction rather than shared
item-level mistakes. It is partly that: the correlation between how similar two
judges' biases are and their phi is strong (-0.803 across the 171 admissible pairs, so
similar-bias pairs correlate more). But phi computed on correct-only items, where shared leniency
cannot operate, is still 0.307. A pure-leniency account cannot produce that. The
error correlation is real and partly, not wholly, explained by shared bias
direction. The probe is committed as `scripts/agreement/probe_phi_mechanism.py`.

## Experiment 2 results

The question is whether a meta-judge that grades a judge's verdict, seeing the
item, the answer, and the verdict but never the ground truth, does better or
worse when it shares a vendor with the judge. Two published results predict
opposite signs. Lu et al. (arXiv:2512.02304, 37 models) find cross-family
verification more effective than within-family, which predicts a related
meta-judge catches fewer errors. Pinto (arXiv:2607.06596) finds an in-lineage
sabotage monitor catches more than an off-lineage one, which predicts the
reverse, though that monitor is calibrated on the target family and this one is
not.

The design is fully crossed: 10 meta-judges by 6 focal judges, 60 cells, each
contrast computed within meta-judge so that meta-judge ability is held fixed
while the family relationship varies. The sample per focal judge is error-
enriched (up to 40 false passes, 40 false fails, 40 correct verdicts), so rates
are reported per stratum, never pooled. A cell backed by fewer than 15
observations in a stratum is flagged under-determined and excluded, per the
pre-registration.

A related meta-judge catches fewer of the judge's errors. **Correction, 2 September 2026: this effect is carried by the same-model (self-grading) cells; excluding them the difference is −0.058, p 0.28, and the vendor-level reading is withdrawn.** On false passes, which
is where these lenient judges make most of their errors, the related-minus-
unrelated difference is -0.102, 95% CI [-0.151, -0.051], sign-flip p 0.0107, and
9 of 10 meta-judges are individually negative. On errors in either direction the
difference is -0.106 [-0.160, -0.049], p 0.0130. The interval bootstraps the 10
per-meta-judge paired differences, so it clusters at the meta-judge level rather
than treating the 60 cells as independent; with only 10 clusters the sign-flip
permutation p, which is exact under exchangeability of the pairing, is the
primary inference and the bootstrap interval is the supporting one, and the two
agree. This confirms the pre-registered hypothesis, and the author's committed
prediction (same-vendor catches 10 to 25 percentage points fewer, concentrated on
false passes) is correct. The direction
supports the cross-family-better result and runs against the in-lineage-better
one, with the calibration caveat above.

Self-grading is the extreme case. Cells where the meta-judge is the same model as
the judge catch 0.183 of false passes; different-vendor cells catch 0.381.

The predicted asymmetry is present on one arm only. On false fails the difference
is -0.062 [-0.131, +0.007], p 0.187, and 21 of 60 cells are under-determined
because these judges rarely false-fail, leaving 7 usable meta-judges. So the
effect is significant on false passes and not detected on false fails at reduced
power, which is weaker than a clean dissociation between the two error
directions. False alarms on correct verdicts show no significant difference
(-0.017 [-0.063, +0.027], p 0.494).

What the mechanism is remains open, and an exploratory check that tried to settle
it did not. A related meta-judge endorses the judge's verdict more often overall
(+0.072, CI [+0.027, +0.118], p 0.027, ignoring ground truth). Two readings
survive: uniform agreeableness (it agrees more with a related judge whether or
not the verdict was right) and selective failure (it specifically misses a
related judge's mistakes). The raw lift is larger on wrong verdicts (+0.107) than
on correct ones (+0.017), which looks like selective failure, but endorsement on
correct verdicts is near ceiling, so there is far less room to move there and a
smaller lift is what agreeableness would also produce. Normalising each lift by
the room available (one minus the unrelated baseline) gives 0.206 of headroom on
errors against -0.001 on correct verdicts, a paired difference of +0.207, but the
95% CI over 10 meta-judges is [-0.196, +0.638] (sign-flip p 0.395): the estimator
is too noisy at this sample to distinguish the two mechanisms. This design cannot
separate them, and no claim is made about which holds. What does not depend on the
mechanism is the pre-registered result above.

## What would falsify the conclusions

Experiment 1's error-correlation claim would be undercut if a roster with a wider
accuracy spread, or one that is not almost uniformly lenient, produced mean phi
near zero; the -0.803 bias-similarity correlation says leniency is doing part of
the work, and a bias-balanced roster is the test. The domain result would be
undercut if phi collapsed on a third domain with a different answer format. The
agreement-does-not-admit-low-accuracy null is specific to a roster of capable
judges; it would break on a roster including more genuinely bad-but-confident
judges, which is why the counterexample hunt is reported as a null under this
roster and not as a general law.

Experiment 2's result would be undercut if the within-vendor deficit vanished
once meta-judge accuracy is matched more tightly than the within-meta-judge
pairing already does, or if it reversed on a task where the judged property is
reasoning validity rather than final-answer correctness. The single largest
threat is that "same vendor" is a coarse proxy: a result driven by two Anthropic
checkpoints sharing a verdict style is a weaker claim than one driven by shared
weights, and only the open-weight same-base cells speak to the latter, of which
there are too few here to carry the finding alone.

## Reproducing

    python scripts/agreement/fetch_items.py
    python scripts/agreement/generate_answers.py    # needs API keys + Ollama
    python scripts/agreement/build_judged_set.py
    python scripts/agreement/run_judges.py
    python scripts/agreement/run_meta_judges.py
    python scripts/agreement/build_report.py
    python scripts/agreement/probe_phi_mechanism.py
    pytest tests/test_agreement.py -q

The committed `data/agreement/` holds every verbatim model output, so
`build_report.py` recomputes every number with no model access and no keys.
Recomputation validates the arithmetic over the stored outputs, not the
instrumentation that produced them: a reproduced phi is not an independently
collected phi, and the judge verdicts are a trusted base, not verified truth.
The pre-registration, its two amendments, and a full deviations log with the
timing of every change relative to seeing data are in the repository root.

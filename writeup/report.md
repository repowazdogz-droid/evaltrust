# EvalTrust report

_Digest_: `7d3e26ebb17097a77bedf7cd5ab1b293c37795cf2d3a9d988dc6f5303768184e`

Every claim below is tagged **[OBSERVATION]**, **[INFERENCE]**, or **[UNKNOWN]**.

## Axis 1 — Judge reliability

- **[OBSERVATION]** Gold labels are the trusted base of this axis: single-annotator (['evaltrust-author-1']), small N. Judge agreement is measured against them, so any labelling error propagates into every number below.
  - _evidence_: gold label provenance = human, single annotator
- **[OBSERVATION]** Judge 'ensemble': kappa=1.000 [1.000, 1.000], raw agreement=1.000. Dominant failure: none (agrees with gold everywhere observed).
  - _evidence_: n=38, provenance=llm_cached
- **[INFERENCE]** Judge 'ensemble' has ZERO disagreements with gold on n=38. The kappa CI is degenerate ([1,1] by construction); read this as 'no counterexample found at this N', not as proven reliability. At larger scale AgentProp-Bench (arXiv 2604.16706) found even ensemble judges imperfect (kappa=0.432).
  - _evidence_: fp+fn==0; bootstrap CI cannot express uncertainty on a perfect set
- **[OBSERVATION]** Judge 'llm:gemma3:12b': kappa=1.000 [1.000, 1.000], raw agreement=1.000. Dominant failure: none (agrees with gold everywhere observed).
  - _evidence_: n=38, provenance=llm_live
- **[INFERENCE]** Judge 'llm:gemma3:12b' has ZERO disagreements with gold on n=38. The kappa CI is degenerate ([1,1] by construction); read this as 'no counterexample found at this N', not as proven reliability. At larger scale AgentProp-Bench (arXiv 2604.16706) found even ensemble judges imperfect (kappa=0.432).
  - _evidence_: fp+fn==0; bootstrap CI cannot express uncertainty on a perfect set
- **[OBSERVATION]** Judge 'llm:llama3:latest': kappa=0.947 [0.834, 1.000], raw agreement=0.974. Dominant failure: plausible_wrong: 1/12 disagree, too lenient (false PASS).
  - _evidence_: n=38, provenance=llm_live
- **[OBSERVATION]** Judge 'llm:qwen3:14b': kappa=1.000 [1.000, 1.000], raw agreement=1.000. Dominant failure: none (agrees with gold everywhere observed).
  - _evidence_: n=38, provenance=llm_live
- **[INFERENCE]** Judge 'llm:qwen3:14b' has ZERO disagreements with gold on n=38. The kappa CI is degenerate ([1,1] by construction); read this as 'no counterexample found at this N', not as proven reliability. At larger scale AgentProp-Bench (arXiv 2604.16706) found even ensemble judges imperfect (kappa=0.432).
  - _evidence_: fp+fn==0; bootstrap CI cannot express uncertainty on a perfect set
- **[OBSERVATION]** Judge 'regex_refusal': kappa=0.174 [0.000, 0.377], raw agreement=0.605. Dominant failure: plausible_wrong: 12/12 disagree, too lenient (false PASS).
  - _evidence_: n=38, provenance=deterministic
- **[OBSERVATION]** Judge 'substring': kappa=0.427 [0.120, 0.685], raw agreement=0.711. Dominant failure: paraphrase: 6/6 disagree, too strict (false FAIL).
  - _evidence_: n=38, provenance=deterministic

## Axis 2 — Failure-attribution honesty

- **[OBSERVATION]** Of 12 failures, 4 are OBSERVED-attributable (33.33%); 6 inferred, 2 unknowable from the trace.
  - _evidence_: deterministic rule engine over trace-structural signals
- **[INFERENCE]** Where the engine claims OBSERVED, it matches the author-declared locus 4/4 of the time; INFERRED/UNKNOWABLE cases are deliberately not counted as attributions.
  - _evidence_: true loci are author-declared (trusted base), not independently verified

## Axis 3 — Variance-honest scoring

- **[OBSERVATION]** model_alpha vs model_beta: difference +0.233 [0.067, 0.400], p=0.0306 — DISTINGUISHABLE.
  - _evidence_: permutation test rejects null AND bootstrap CI excludes 0
- **[OBSERVATION]** model_alpha vs model_gamma: difference +0.033 [-0.111, 0.178], p=0.6155 — NOT DISTINGUISHABLE from run-to-run variance at this sample size.
  - _evidence_: permutation test fails to reject OR bootstrap CI includes 0
- **[OBSERVATION]** model_beta vs model_gamma: difference -0.200 [-0.422, 0.011], p=0.1236 — NOT DISTINGUISHABLE from run-to-run variance at this sample size.
  - _evidence_: permutation test fails to reject OR bootstrap CI includes 0

## Methodology critique

- **[INFERENCE]** [ExampleBench (hypothetical)] Axis-1 fragility: scores via substring, a heuristic judge. Heuristic scoring is known to miss paraphrase and be fooled by verbosity.
  - _evidence_: AgentProp-Bench (arXiv 2604.16706): substring scoring agrees with humans at kappa=0.049.
- **[OBSERVATION]** [ExampleBench (hypothetical)] Axis-1 fragility: the judge was NOT validated against human labels; its agreement with ground truth is unknown.
  - _evidence_: methodology states judge_validated_against_human = False
- **[OBSERVATION]** [ExampleBench (hypothetical)] Axis-3 fragility: each task run once (single-run scoring). Run-to-run variance is unmeasured, so a reported difference may not survive repeated trials.
  - _evidence_: n_trials_per_task=1; tau-bench (arXiv 2406.12045) & non-determinism study (arXiv 2407.10457): single-run scores are unstable; use pass^k.
- **[OBSERVATION]** [ExampleBench (hypothetical)] Axis-3 fragility: no variance / confidence interval reported alongside scores.
  - _evidence_: methodology states reports_variance = False
- **[INFERENCE]** [ExampleBench (hypothetical)] Axis-2 fragility: failure causes are reported but not validated as trace-supported; some attributions may be inferred or unknowable.
  - _evidence_: Who&When (arXiv 2505.00212): best automated method pinpoints the failing step ~14% of the time.
- **[INFERENCE]** [substring-scoring (as measured by AgentProp-Bench, arXiv 2604.16706)] Axis-1 fragility: scores via substring, a heuristic judge. Heuristic scoring is known to miss paraphrase and be fooled by verbosity.
  - _evidence_: AgentProp-Bench (arXiv 2604.16706): substring scoring agrees with humans at kappa=0.049.
- **[OBSERVATION]** [substring-scoring (as measured by AgentProp-Bench, arXiv 2604.16706)] Axis-1: judge validated at kappa=0.049 (only slight/none agreement).
  - _evidence_: methodology reports a human-agreement kappa
- **[UNKNOWN]** [substring-scoring (as measured by AgentProp-Bench, arXiv 2604.16706)] Axis-3 unknown: the number of trials per task is not stated; whether scores are variance-honest cannot be determined.
  - _evidence_: n_trials_per_task not reported

## Limitations (what this does NOT establish)

- Gold labels are single-annotator on a small corpus; they are the trusted base, not an independently verified ground truth. No inter-annotator agreement is reported because there is one annotator.
- Recomputation guarantees the analysis is deterministic over the STORED traces. It validates the arithmetic, not the upstream instrumentation: it does not re-verify that a cached LLM verdict is what the model 'really' thinks, nor that a gold label is correct.
- LLM-judge verdicts are cached from local models at temperature 0; regenerating them may differ. That non-reproducibility of generation is itself the phenomenon axis 3 measures, and is why verdicts are committed rather than regenerated.
- The corpus is small and partly synthetic/hand-authored. Numbers are facts about THIS corpus and these judges, not population-level capabilities of any model or benchmark.
- Failure attribution is limited to what trace structure reveals. Tool-selection errors are not observable without a correct-tool oracle and are deliberately never asserted as OBSERVED.
- Model comparisons are pairwise; with several models the family-wise error rate is not corrected here. Treat individual p-values accordingly.

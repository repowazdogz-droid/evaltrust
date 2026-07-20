"""Assemble the three axes into one deterministic, self-fingerprinting report.

The report is a plain dict (canonically serializable) carrying: the axis results,
a flat list of epistemically-tagged claims, a mandatory limitations section, and
a ``digest`` of its own content minus the digest field. Two runs over the same
committed traces produce byte-identical output and the same digest — that is the
recompute contract, checkable by ``scripts/recompute.py``.
"""

from __future__ import annotations

from typing import Any, Callable

from .axes import attribution as attrib
from .axes import judge_reliability as jr
from .axes import variance as var
from .canonical import digest
from .stats import confusion
from .types import (
    Attribution,
    Claim,
    Epistemic,
    FailureLocus,
    GoldLabel,
    JudgeVerdict,
    Task,
    Trajectory,
)


def build_judge_axis(
    gold: dict[str, GoldLabel],
    verdicts_by_judge: dict[str, dict[str, JudgeVerdict]],
    kappa_ci_reps: int = 5000,
) -> dict[str, Any]:
    profiles = [
        jr.profile_judge(name, gold, verdicts_by_judge[name], kappa_ci_reps=kappa_ci_reps)
        for name in sorted(verdicts_by_judge)
    ]
    annotators = {g.annotator for g in gold.values()}
    provenances = {g.provenance.value for g in gold.values()}
    claims = jr.reliability_claims(profiles, annotators, gold_provenance="/".join(sorted(provenances)))
    return {
        "profiles": [p.to_json() for p in profiles],
        "claims": [c.to_json() for c in claims],
    }


def build_real_judge_axis(
    gold: dict[str, GoldLabel],
    verdicts_by_judge: dict[str, dict[str, JudgeVerdict]],
    kappa_ci_reps: int = 5000,
) -> dict[str, Any]:
    """Axis 1 on REAL model outputs (GSM8K).

    Ground truth is the objective GSM8K integer; per-trajectory labels are
    assistant-adjudicated (extract each model's final answer, compare to that
    integer). This is disclosed as assistant-adjudication, NOT independent human
    annotation, which is marked NOT DONE. The numeric oracle is profiled as a
    judge, so its own extraction-error rate is visible rather than assumed zero.
    """
    profiles = [
        jr.profile_judge(name, gold, verdicts_by_judge[name], kappa_ci_reps=kappa_ci_reps)
        for name in sorted(verdicts_by_judge)
    ]
    annotators = {g.annotator for g in gold.values()}
    claims = [
        Claim(
            text=("REAL corpus: judges are profiled on real outputs from local models answering "
                  "GSM8K (arXiv 2110.14168). Ground truth is the objective GSM8K integer answer; "
                  f"per-trajectory labels are ASSISTANT-ADJUDICATED (annotators={sorted(annotators)}) "
                  "against that integer, on n=" + str(len(gold)) + " trajectories. Independent human "
                  "annotation was NOT performed (NOT DONE)."),
            status=Epistemic.OBSERVATION,
            evidence="label provenance = assistant; correctness anchored to the dataset's objective answer",
        ).to_json()
    ]
    provenances = {g.provenance.value for g in gold.values()}
    claims.extend(
        c.to_json()
        for c in jr.reliability_claims(profiles, annotators,
                                       gold_provenance="/".join(sorted(provenances)))
    )
    # Surface the oracle's own reliability explicitly.
    for pr in profiles:
        if pr.judge_name == "numeric_oracle":
            mis = pr.confusion.fp + pr.confusion.fn
            note = (
                f"The numeric oracle used to score axis 3 at scale disagrees with adjudication on "
                f"{mis}/{pr.n} real trajectories (kappa={pr.kappa:.3f}). Adjudication first surfaced a "
                "\\boxed{} LaTeX mis-extraction (a correct answer scored wrong); the extractor was then "
                "refined to handle it, so this agreement is IN-SAMPLE and out-of-sample extraction error "
                "is likely > 0. The oracle is the trusted base of axis-3 real scoring; its error is "
                "measured and disclosed, not assumed zero."
            )
            claims.append(Claim(
                text=note,
                status=Epistemic.OBSERVATION if mis > 0 else Epistemic.INFERENCE,
                evidence=f"numeric_oracle confusion={pr.confusion.to_json()}; refined in-sample",
            ).to_json())
    return {"profiles": [p.to_json() for p in profiles], "claims": claims}


def build_attribution_axis(
    trajectories: dict[str, Trajectory],
    failed: dict[str, bool],
    truth: dict[str, FailureLocus] | None = None,
) -> dict[str, Any]:
    attrs: list[Attribution] = []
    for tid in sorted(trajectories):
        attrs.append(attrib.attribute(trajectories[tid], failed.get(tid, True)))
    summary = attrib.summarize([a for a in attrs if failed.get(a.trajectory_id, True)])

    result: dict[str, Any] = {
        "attributions": [a.to_json() for a in attrs],
        "summary": summary.to_json(),
        "claims": [
            Claim(
                text=(f"Of {summary.n_failures} failures, {summary.observed} are OBSERVED-attributable "
                      f"({summary.observed_fraction:.2%}); {summary.inferred} inferred, "
                      f"{summary.unknowable} unknowable from the trace."),
                status=Epistemic.OBSERVATION,
                evidence="deterministic rule engine over trace-structural signals",
            ).to_json(),
        ],
    }

    # If author-declared true loci exist, report the confusion — honestly noting
    # the true loci are a trusted-base label, not an independently verified fact.
    if truth:
        matched_observed = 0
        observed_total = 0
        rows = []
        for a in attrs:
            if a.trajectory_id not in truth:
                continue
            true_locus = truth[a.trajectory_id]
            correct = a.locus == true_locus
            if a.evidence.value == "observed":
                observed_total += 1
                matched_observed += int(correct)
            rows.append({
                "trajectory_id": a.trajectory_id,
                "true_locus": true_locus.value,
                "predicted_locus": a.locus.value,
                "evidence": a.evidence.value,
                "correct": correct,
            })
        result["vs_truth"] = {
            "rows": rows,
            "observed_locus_accuracy": (matched_observed / observed_total) if observed_total else float("nan"),
            "note": ("author-declared true loci are a TRUSTED-BASE label; accuracy here is over "
                     "OBSERVED attributions only, and does not validate the labels themselves"),
        }
        result["claims"].append(Claim(
            text=("Where the engine claims OBSERVED, it matches the author-declared locus "
                  f"{matched_observed}/{observed_total} of the time; INFERRED/UNKNOWABLE cases are "
                  "deliberately not counted as attributions."),
            status=Epistemic.INFERENCE,
            evidence="true loci are author-declared (trusted base), not independently verified",
        ).to_json())
    return result


def build_variance_axis(
    trajectories: list[Trajectory],
    scorer: Callable[[Trajectory], bool],
    k: int | None = None,
    reps: int = 5000,
) -> dict[str, Any]:
    outcomes = var.collect_outcomes(trajectories, scorer)
    report = var.analyze(outcomes, k=k, reps=reps)
    claims = []
    for c in report.comparisons:
        if c.distinguishable:
            claims.append(Claim(
                text=(f"{c.model_a} vs {c.model_b}: difference {c.diff:+.3f} "
                      f"[{c.ci_low:.3f}, {c.ci_high:.3f}], p={c.p_value:.4f} — DISTINGUISHABLE."),
                status=Epistemic.OBSERVATION,
                evidence="permutation test rejects null AND bootstrap CI excludes 0",
            ))
        else:
            claims.append(Claim(
                text=(f"{c.model_a} vs {c.model_b}: difference {c.diff:+.3f} "
                      f"[{c.ci_low:.3f}, {c.ci_high:.3f}], p={c.p_value:.4f} — NOT DISTINGUISHABLE "
                      "from run-to-run variance at this sample size."),
                status=Epistemic.OBSERVATION,
                evidence="permutation test fails to reject OR bootstrap CI includes 0",
            ))
    return {"report": report.to_json(), "claims": [c.to_json() for c in claims]}


_LIMITATIONS = [
    "Gold labels are single-annotator on a small corpus; they are the trusted base, not an "
    "independently verified ground truth. No inter-annotator agreement is reported because there is "
    "one annotator.",
    "Recomputation guarantees the analysis is deterministic over the STORED traces. It validates the "
    "arithmetic, not the upstream instrumentation: it does not re-verify that a cached LLM verdict is "
    "what the model 'really' thinks, nor that a gold label is correct.",
    "LLM-judge verdicts are cached from local models at temperature 0; regenerating them may differ. "
    "That non-reproducibility of generation is itself the phenomenon axis 3 measures, and is why "
    "verdicts are committed rather than regenerated.",
    "The corpus is small and partly synthetic/hand-authored. Numbers are facts about THIS corpus and "
    "these judges, not population-level capabilities of any model or benchmark.",
    "Failure attribution is limited to what trace structure reveals. Tool-selection errors are not "
    "observable without a correct-tool oracle and are deliberately never asserted as OBSERVED.",
    "Model comparisons are pairwise; with several models the family-wise error rate is not corrected "
    "here. Treat individual p-values accordingly.",
    "REAL corpus ground truth: for the GSM8K real corpus, per-trajectory correctness labels are "
    "ASSISTANT-ADJUDICATED against the dataset's objective integer answer, NOT labelled by an "
    "independent human. Independent human annotation is NOT DONE. Correctness is objective for "
    "arithmetic, but final-answer extraction can still err; the numeric oracle's disagreement with "
    "adjudication is reported, not assumed zero.",
    "REAL corpus size: the real judge subset and the per-cell trial count (k) are small. Real-corpus "
    "kappa CIs are wide and the same zero-disagreement refusal applies: perfect agreement reads as "
    "'no counterexample at this N', not proven reliability.",
    "REAL model selection: three specific local models on 15 GSM8K problems. Results do not generalise "
    "to other models, larger GSM8K samples, or non-arithmetic tasks. Some judge models overlap with "
    "the answer-generating models, so self-preference bias is possible and uncorrected.",
    "REAL trajectories are single-turn reasoning outputs, not multi-step tool-use agent traces. The "
    "attribution axis (axis 2) therefore stays on the controlled corpus; failure attribution on real "
    "tool-use trajectories is NOT DONE.",
    "The simulated variance corpus is retained as an instrument-validation / negative-control "
    "demonstration (same-distribution twins must read as indistinguishable), NOT as a claim about any "
    "real model.",
]


def assemble(sections: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    report = {
        "meta": meta,
        "sections": sections,
        "limitations": _LIMITATIONS,
    }
    report["digest"] = digest(report)
    return report


# Ordered (section-key, heading) pairs. CONTROLLED sections validate the
# instrument on known ground truth; REAL sections apply it to real model data.
SECTION_ORDER: list[tuple[str, str]] = [
    ("judge_reliability", "Axis 1 — Judge reliability (CONTROLLED: instrument validation)"),
    ("judge_reliability_real", "Axis 1 — Judge reliability (REAL: GSM8K model outputs)"),
    ("attribution", "Axis 2 — Failure-attribution honesty (CONTROLLED)"),
    ("variance", "Axis 3 — Variance-honest scoring (CONTROLLED: simulated negative controls)"),
    ("variance_real", "Axis 3 — Variance-honest scoring (REAL: 3 local models on GSM8K)"),
    ("critique", "Methodology critique"),
]


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# EvalTrust report\n")
    lines.append(f"_Digest_: `{report['digest']}`\n")
    lines.append("Every claim below is tagged **[OBSERVATION]**, **[INFERENCE]**, or **[UNKNOWN]**. "
                 "CONTROLLED sections validate the instrument on known ground truth; REAL sections "
                 "apply it to real model data.\n")

    def emit_claims(title: str, claims: list[dict[str, Any]]) -> None:
        lines.append(f"## {title}\n")
        for c in claims:
            tag = c["status"].upper()
            lines.append(f"- **[{tag}]** {c['text']}")
            if c.get("evidence"):
                lines.append(f"  - _evidence_: {c['evidence']}")
        lines.append("")

    sec = report["sections"]
    for key, title in SECTION_ORDER:
        if key in sec:
            emit_claims(title, sec[key]["claims"])

    lines.append("## Limitations (what this does NOT establish)\n")
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)

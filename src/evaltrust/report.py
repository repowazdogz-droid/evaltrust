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
    claims = jr.reliability_claims(profiles, annotators)
    return {
        "profiles": [p.to_json() for p in profiles],
        "claims": [c.to_json() for c in claims],
    }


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
]


def assemble(sections: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    report = {
        "meta": meta,
        "sections": sections,
        "limitations": _LIMITATIONS,
    }
    report["digest"] = digest(report)
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# EvalTrust report\n")
    lines.append(f"_Digest_: `{report['digest']}`\n")
    lines.append("Every claim below is tagged **[OBSERVATION]**, **[INFERENCE]**, or **[UNKNOWN]**.\n")

    def emit_claims(title: str, claims: list[dict[str, Any]]) -> None:
        lines.append(f"## {title}\n")
        for c in claims:
            tag = c["status"].upper()
            lines.append(f"- **[{tag}]** {c['text']}")
            if c.get("evidence"):
                lines.append(f"  - _evidence_: {c['evidence']}")
        lines.append("")

    sec = report["sections"]
    if "judge_reliability" in sec:
        emit_claims("Axis 1 — Judge reliability", sec["judge_reliability"]["claims"])
    if "attribution" in sec:
        emit_claims("Axis 2 — Failure-attribution honesty", sec["attribution"]["claims"])
    if "variance" in sec:
        emit_claims("Axis 3 — Variance-honest scoring", sec["variance"]["claims"])
    if "critique" in sec:
        emit_claims("Methodology critique", sec["critique"]["claims"])

    lines.append("## Limitations (what this does NOT establish)\n")
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)

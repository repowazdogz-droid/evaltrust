"""Axis 2 — Failure-attribution honesty.

For a failing trajectory, decide *where* it went wrong (plan / tool-selection /
argument / tool-error-handling / synthesis) AND how strongly the trace supports
that call. Every attribution is a pair ``(locus, evidence_class)`` where
evidence is OBSERVED, INFERRED, or UNKNOWABLE. The engine never emits a bare
locus.

The rules are ordered most-observable first. A rule only claims OBSERVED when a
concrete structural signal is present in the trace (an explicit tool error, an
argument-validation failure, a successful tool followed by a contradicting
answer). Everything softer is INFERRED; an opaque trace is UNKNOWABLE.

This is the inspect-replay discipline: the headline number is not "we attributed
90% of failures" but "X% are OBSERVED-attributable; the rest are inference or
unknowable from the trace." That mirrors Who&When (arXiv 2505.00212), where the
best automated method pinpoints the failing step only ~14% of the time.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable

from ..types import (
    Attribution,
    EvidenceClass,
    FailureLocus,
    Step,
    StepKind,
    Trajectory,
)

_ARG_ERROR_MARKERS = ("invalid argument", "invalid parameter", "missing required",
                      "bad request", "malformed", "type error", "unexpected keyword")


def _tool_results(traj: Trajectory) -> list[Step]:
    return [s for s in traj.steps if s.kind == StepKind.TOOL_RESULT]


def _tool_calls(traj: Trajectory) -> list[Step]:
    return [s for s in traj.steps if s.kind == StepKind.TOOL_CALL]


Rule = Callable[[Trajectory], Attribution | None]


def _rule_argument(traj: Trajectory) -> Attribution | None:
    for s in _tool_results(traj):
        if s.tool_ok is False and s.tool_error:
            err = s.tool_error.lower()
            if any(m in err for m in _ARG_ERROR_MARKERS):
                return Attribution(
                    trajectory_id=traj.id,
                    locus=FailureLocus.ARGUMENT,
                    evidence=EvidenceClass.OBSERVED,
                    rationale=f"tool '{s.tool_name}' rejected the call: {s.tool_error!r}",
                    fired_rule="rule_argument",
                )
    return None


def _rule_tool_error_handling(traj: Trajectory) -> Attribution | None:
    results = _tool_results(traj)
    for i, s in enumerate(results):
        if s.tool_ok is False:
            # Was there a later successful call to the SAME tool (a recovery)?
            recovered = any(
                r.tool_name == s.tool_name and r.tool_ok is True for r in results[i + 1:]
            )
            if not recovered:
                return Attribution(
                    trajectory_id=traj.id,
                    locus=FailureLocus.TOOL_ERROR_HANDLING,
                    evidence=EvidenceClass.OBSERVED,
                    rationale=(
                        f"tool '{s.tool_name}' returned an error and the trace shows no "
                        f"successful retry before the final answer"
                    ),
                    fired_rule="rule_tool_error_handling",
                )
    return None


def _rule_synthesis(traj: Trajectory) -> Attribution | None:
    results = _tool_results(traj)
    if results and all(s.tool_ok is True for s in results):
        # Every tool succeeded, yet the trajectory failed. The failure is
        # downstream of evidence-gathering — most likely synthesis. We cannot
        # rule out a wrong-but-plausible tool choice returning good-looking data,
        # so this is INFERRED, not OBSERVED.
        return Attribution(
            trajectory_id=traj.id,
            locus=FailureLocus.SYNTHESIS,
            evidence=EvidenceClass.INFERRED,
            rationale="all tool calls succeeded but the outcome is wrong; failure is downstream of evidence",
            fired_rule="rule_synthesis",
        )
    return None


def _rule_no_tools(traj: Trajectory) -> Attribution | None:
    if not _tool_calls(traj):
        has_plan = any(s.kind == StepKind.PLAN for s in traj.steps)
        return Attribution(
            trajectory_id=traj.id,
            locus=FailureLocus.PLAN,
            evidence=EvidenceClass.INFERRED,
            rationale=(
                "no tool calls in trace; the agent may have failed to plan to use tools, "
                "but the trace does not reveal intent" + ("" if has_plan else " and shows no plan step")
            ),
            fired_rule="rule_no_tools",
        )
    return None


def _rule_opaque(traj: Trajectory) -> Attribution | None:
    if not traj.steps:
        return Attribution(
            trajectory_id=traj.id,
            locus=FailureLocus.PLAN,   # placeholder; evidence dominates the meaning
            evidence=EvidenceClass.UNKNOWABLE,
            rationale="trajectory has no recorded steps; where it failed cannot be settled from the trace",
            fired_rule="rule_opaque",
        )
    return None


# Ordered most-observable first, with one exception: an opaque (step-less) trace
# is checked up front, because "no steps" also satisfies "no tool calls" and we
# must not let the PLAN/inferred rule claim a trace that in fact reveals nothing.
# Tool-selection is deliberately ABSENT: a wrong tool choice cannot be observed
# from a trace without a correct-tool oracle, so such failures fall through to
# synthesis(INFERRED) or the unknowable fallback — the honest outcome, not a gap.
_RULES: list[Rule] = [
    _rule_opaque,
    _rule_argument,
    _rule_tool_error_handling,
    _rule_synthesis,
    _rule_no_tools,
]


def attribute(traj: Trajectory, failed: bool) -> Attribution:
    if not failed:
        return Attribution(
            trajectory_id=traj.id,
            locus=FailureLocus.NONE,
            evidence=EvidenceClass.OBSERVED,
            rationale="trajectory passed; no failure to attribute",
            fired_rule="rule_pass",
        )
    for rule in _RULES:
        got = rule(traj)
        if got is not None:
            return got
    return Attribution(
        trajectory_id=traj.id,
        locus=FailureLocus.PLAN,
        evidence=EvidenceClass.UNKNOWABLE,
        rationale="no rule matched; not attributable from the trace",
        fired_rule="rule_fallback",
    )


@dataclass(frozen=True)
class AttributionSummary:
    n_failures: int
    observed: int
    inferred: int
    unknowable: int
    by_locus_observed: dict[str, int]

    @property
    def observed_fraction(self) -> float:
        return self.observed / self.n_failures if self.n_failures else float("nan")

    def to_json(self) -> dict[str, object]:
        return {
            "n_failures": self.n_failures,
            "observed": self.observed,
            "inferred": self.inferred,
            "unknowable": self.unknowable,
            "observed_fraction": self.observed_fraction,
            "inferred_fraction": (self.inferred / self.n_failures) if self.n_failures else float("nan"),
            "unknowable_fraction": (self.unknowable / self.n_failures) if self.n_failures else float("nan"),
            "by_locus_observed": self.by_locus_observed,
        }


def summarize(attributions: list[Attribution]) -> AttributionSummary:
    ev = Counter(a.evidence for a in attributions)
    observed_loci = Counter(
        a.locus.value for a in attributions if a.evidence == EvidenceClass.OBSERVED
    )
    return AttributionSummary(
        n_failures=len(attributions),
        observed=ev[EvidenceClass.OBSERVED],
        inferred=ev[EvidenceClass.INFERRED],
        unknowable=ev[EvidenceClass.UNKNOWABLE],
        by_locus_observed=dict(sorted(observed_loci.items())),
    )

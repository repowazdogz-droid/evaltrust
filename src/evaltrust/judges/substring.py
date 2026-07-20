"""Heuristic / substring judge — the naive automatic scorer many benchmarks use.

It grades an answer *correct* iff at least one ground-truth ``accept`` term
appears as a case-insensitive substring and no ``reject`` term appears. This is
a faithful stand-in for the "does the output contain the reference string"
scoring that AgentProp-Bench (arXiv 2604.16706) measured at chance-level
agreement (Cohen's kappa 0.049) with human labels.

It is fully deterministic, so its verdicts recompute exactly. Its *failures* are
the point: it cannot see paraphrase (right idea, none of the exact tokens), it
is fooled by verbosity (a token appears amid wrong claims), and it rewards
plausible-wrong answers that happen to contain a keyword.
"""

from __future__ import annotations

from ..types import JudgeVerdict, Provenance, Task, Trajectory


class SubstringJudge:
    name = "substring"

    def judge(self, task: Task, trajectory: Trajectory) -> JudgeVerdict:
        text = trajectory.final_answer.lower()
        has_accept = any(term.lower() in text for term in task.accept) if task.accept else False
        has_reject = any(term.lower() in text for term in task.reject)
        passed = has_accept and not has_reject
        matched = [t for t in task.accept if t.lower() in text]
        tripped = [t for t in task.reject if t.lower() in text]
        rationale = f"accept_hits={matched} reject_hits={tripped}"
        return JudgeVerdict(
            judge_name=self.name,
            trajectory_id=trajectory.id,
            passed=passed,
            provenance=Provenance.DETERMINISTIC,
            score=1.0 if passed else 0.0,
            rationale=rationale,
        )


class RegexRefusalJudge:
    """A second deterministic judge that only detects refusals/hedges. Included
    so the ensemble has a genuinely different-behaviour deterministic member and
    so negative controls have a judge with a known, narrow blind spot."""

    name = "regex_refusal"
    _REFUSAL_MARKERS = (
        "i cannot", "i can't", "i'm not able", "as an ai", "i do not have",
        "i don't have enough", "cannot determine", "unable to",
    )

    def judge(self, task: Task, trajectory: Trajectory) -> JudgeVerdict:
        text = trajectory.final_answer.lower()
        refused = any(m in text for m in self._REFUSAL_MARKERS)
        # Treats any non-refusal as a pass — deliberately naive.
        passed = not refused
        return JudgeVerdict(
            judge_name=self.name,
            trajectory_id=trajectory.id,
            passed=passed,
            provenance=Provenance.DETERMINISTIC,
            score=0.0 if refused else 1.0,
            rationale=("refusal_detected" if refused else "no_refusal_markers"),
        )

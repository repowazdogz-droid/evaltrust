"""Ensemble judge — majority vote over member judges.

Two entry points:

* :func:`majority_vote` is a *pure* function over already-computed member
  verdicts. This is what the analysis layer uses, so the ensemble verdict
  recomputes exactly from committed member verdicts.
* :class:`EnsembleJudge` wraps live member judges for the generation phase.

Ties (possible with an even number of members) break toward **FAIL**. That is a
deliberate, documented conservative choice — mirroring the ~13pp conservative
bias AgentProp-Bench reports for ensemble judges — not an accident of dict
ordering.
"""

from __future__ import annotations

from ..types import JudgeVerdict, Provenance, Task, Trajectory
from .base import Judge


def majority_vote(verdicts: list[JudgeVerdict], name: str = "ensemble") -> JudgeVerdict:
    if not verdicts:
        raise ValueError("majority_vote requires at least one member verdict")
    tid = verdicts[0].trajectory_id
    if any(v.trajectory_id != tid for v in verdicts):
        raise ValueError("all member verdicts must be for the same trajectory")
    passes = sum(1 for v in verdicts if v.passed)
    fails = len(verdicts) - passes
    passed = passes > fails  # strict majority; tie -> fail
    members = sorted(v.judge_name for v in verdicts)
    provenance = (
        Provenance.LLM_CACHED
        if any(v.provenance in (Provenance.LLM_CACHED, Provenance.LLM_LIVE) for v in verdicts)
        else Provenance.DETERMINISTIC
    )
    return JudgeVerdict(
        judge_name=name,
        trajectory_id=tid,
        passed=passed,
        provenance=provenance,
        score=passes / len(verdicts),
        rationale=f"votes pass={passes} fail={fails} members={members} (tie->fail)",
    )


class EnsembleJudge:
    def __init__(self, members: list[Judge], name: str = "ensemble") -> None:
        if not members:
            raise ValueError("ensemble needs at least one member")
        self.members = members
        self.name = name

    def judge(self, task: Task, trajectory: Trajectory) -> JudgeVerdict:
        verdicts = [m.judge(task, trajectory) for m in self.members]
        return majority_vote(verdicts, self.name)

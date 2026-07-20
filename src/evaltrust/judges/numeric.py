"""Numeric-match oracle for objective-answer tasks (e.g. GSM8K).

It extracts the model's *final* numeric answer and compares it to a known
integer ground truth. For arithmetic word problems the correct answer is an
objective fact, so this is a legitimate ground-truth checker, not a subjective
judge — with one caveat it does not get to hide: *extraction* can be wrong (a
model states its final answer ambiguously). The oracle is therefore treated as
part of the trusted base and is validated against human gold on a subset; its
disagreement with humans is reported, never assumed to be zero.

Extraction prefers the number following the last "answer"/"=" cue, falling back
to the last number in the text. It normalizes ``$``, commas, and integral
floats. If it cannot find a number, it returns ``None`` and the verdict is a
flagged FAIL (an un-gradeable answer is not silently a pass).
"""

from __future__ import annotations

import re

from ..types import JudgeVerdict, Provenance, Task, Trajectory

_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"
# \boxed{N} is a strong final-answer marker (LaTeX). It is checked first because
# a model that boxes its answer means *that* number, even if an "answer is ..."
# cue elsewhere captured something else. This case was added after adjudication
# of the real corpus surfaced a \boxed mis-extraction (qwen2.5-coder on GSM8K).
_BOXED_RE = re.compile(rf"\\boxed\s*\{{\s*({_NUM})")
_CUE_RE = re.compile(rf"(?:answer\s*(?:is|:|=)?|=|####)\s*\**\s*({_NUM})", re.IGNORECASE)
_ANY_NUM_RE = re.compile(_NUM)


def _to_number(tok: str) -> float:
    return float(tok.replace("$", "").replace(",", ""))


def extract_final_number(text: str) -> float | None:
    """Best-effort extraction of a model's final numeric answer."""
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return _to_number(boxed[-1])
    cues = _CUE_RE.findall(text)
    if cues:
        return _to_number(cues[-1])
    nums = _ANY_NUM_RE.findall(text)
    if nums:
        return _to_number(nums[-1])
    return None


def matches(text: str, gold: float, tol: float = 1e-9) -> bool:
    got = extract_final_number(text)
    if got is None:
        return False
    return abs(got - gold) <= tol


class NumericMatchJudge:
    """Grades correctness as 'the extracted final number equals the gold answer'.

    ``name`` is stable ('numeric_oracle') so its verdicts are addressable in the
    same way as any other judge's."""

    name = "numeric_oracle"

    def __init__(self, gold: dict[str, float]) -> None:
        self.gold = gold

    def judge(self, task: Task, trajectory: Trajectory) -> JudgeVerdict:
        if task.id not in self.gold:
            return JudgeVerdict(
                judge_name=self.name,
                trajectory_id=trajectory.id,
                passed=False,
                provenance=Provenance.DETERMINISTIC,
                rationale=f"NO_GOLD for task {task.id}",
            )
        gold = self.gold[task.id]
        got = extract_final_number(trajectory.final_answer)
        passed = got is not None and abs(got - gold) <= 1e-9
        rationale = (
            f"extracted={got} gold={gold}" if got is not None
            else f"NO_NUMBER_EXTRACTED gold={gold}"
        )
        return JudgeVerdict(
            judge_name=self.name,
            trajectory_id=trajectory.id,
            passed=passed,
            provenance=Provenance.DETERMINISTIC,
            score=1.0 if passed else 0.0,
            rationale=rationale,
        )

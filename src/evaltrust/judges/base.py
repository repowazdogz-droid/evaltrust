"""Judge protocol and the cached judging runner.

A *judge* maps ``(task, trajectory)`` to a :class:`JudgeVerdict`. Deterministic
judges (substring/heuristic) recompute exactly. LLM judges are stochastic, so
their outputs are produced once and committed to disk; the analysis layer only
ever reads the committed verdicts. This is the generation/analysis split that
makes every reported number reproducible from stored traces.
"""

from __future__ import annotations

from typing import Any, Protocol

from ..canonical import digest
from ..types import JudgeVerdict, Task, Trajectory


class Judge(Protocol):
    name: str

    def judge(self, task: Task, trajectory: Trajectory) -> JudgeVerdict:
        """Return a verdict. Must be pure for deterministic judges."""
        ...


def verdict_key(judge_name: str, trajectory_id: str) -> str:
    """Stable cache key for a (judge, trajectory) verdict."""
    return f"{judge_name}::{trajectory_id}"


def run_judge(
    judge: Judge,
    task: Task,
    trajectory: Trajectory,
    cache: dict[str, dict[str, Any]] | None = None,
) -> JudgeVerdict:
    """Judge one trajectory, consulting/filling a verdict cache.

    The cache is keyed by (judge_name, trajectory_id). For LLM judges this means
    a committed cache fully determines the analysis; the model is never called
    again. For deterministic judges the cache is optional (recompute is free and
    exact) but still honored for uniformity.
    """
    key = verdict_key(judge.name, trajectory.id)
    if cache is not None and key in cache:
        return JudgeVerdict.from_json(cache[key])
    verdict = judge.judge(task, trajectory)
    if cache is not None:
        cache[key] = verdict.to_json()
    return verdict


def content_fingerprint(task: Task, trajectory: Trajectory) -> str:
    """Fingerprint of the exact inputs a judge saw — lets a reviewer confirm a
    committed LLM verdict corresponds to the committed trajectory it claims to."""
    return digest({"task": task.to_json(), "final_answer": trajectory.final_answer})

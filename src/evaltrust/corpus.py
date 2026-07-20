"""Loading and saving the on-disk corpus.

The directory layout keeps *raw traces* first-class and separates the three axes'
data so each stays legible:

    data/
      judge/         tasks.json, trajectories.json, gold.json      (axis 1)
      attribution/   trajectories.json, truth.json                 (axis 2)
      variance/      trajectories.json, truth.json                 (axis 3)
      judge_outputs/ <judge>.json                                  (cached verdicts)

``truth.json`` files hold author-declared ground truth (a true failure locus, or
a per-trajectory ground-truth pass/fail). They are the *trusted base* of their
axis and are labelled as such in the writeup — recomputation validates the
arithmetic over them, not their correctness.
"""

from __future__ import annotations

import os

from .canonical import dump, load
from .types import (
    Attribution,
    FailureLocus,
    GoldLabel,
    JudgeVerdict,
    Task,
    Trajectory,
)


# --------------------------------------------------------------------------- #
# Axis 1: judge corpus.
# --------------------------------------------------------------------------- #
def load_tasks(path: str) -> dict[str, Task]:
    return {d["id"]: Task.from_json(d) for d in load(path)}


def save_tasks(tasks: list[Task], path: str) -> None:
    dump([t.to_json() for t in tasks], path)


def load_trajectories(path: str) -> dict[str, Trajectory]:
    return {d["id"]: Trajectory.from_json(d) for d in load(path)}


def save_trajectories(trajs: list[Trajectory], path: str) -> None:
    dump([t.to_json() for t in trajs], path)


def load_gold(path: str) -> dict[str, GoldLabel]:
    return {d["trajectory_id"]: GoldLabel.from_json(d) for d in load(path)}


def save_gold(gold: list[GoldLabel], path: str) -> None:
    dump([g.to_json() for g in gold], path)


# --------------------------------------------------------------------------- #
# Cached judge verdicts.
# --------------------------------------------------------------------------- #
def load_verdicts(path: str) -> dict[str, JudgeVerdict]:
    """Return {trajectory_id: verdict} for one judge."""
    return {d["trajectory_id"]: JudgeVerdict.from_json(d) for d in load(path)}


def save_verdicts(verdicts: list[JudgeVerdict], path: str) -> None:
    dump([v.to_json() for v in sorted(verdicts, key=lambda v: v.trajectory_id)], path)


# --------------------------------------------------------------------------- #
# Axis 2: attribution truth.
# --------------------------------------------------------------------------- #
def load_attribution_truth(path: str) -> dict[str, FailureLocus]:
    return {k: FailureLocus(v) for k, v in load(path).items()}


def save_attribution_truth(truth: dict[str, FailureLocus], path: str) -> None:
    dump({k: v.value for k, v in truth.items()}, path)


# --------------------------------------------------------------------------- #
# Axis 3: variance ground truth.
# --------------------------------------------------------------------------- #
def load_variance_truth(path: str) -> dict[str, bool]:
    return {k: bool(v) for k, v in load(path).items()}


def save_variance_truth(truth: dict[str, bool], path: str) -> None:
    dump({k: bool(v) for k, v in truth.items()}, path)


def data_dir() -> str:
    """Absolute path to the committed data directory (repo-root/data)."""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(here, "data")

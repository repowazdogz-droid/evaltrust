"""Axis 3 — Variance-honest scoring.

Agent runs are stochastic. A single run's pass/fail is a sample, not a
measurement. This axis consumes *per-trial* outcomes (never a pre-collapsed
flag), reports pass@k and pass^k distributions per (model, task), and — the
first-class output — decides for each pair of models whether an observed
capability difference survives run-to-run variance or is indistinguishable from
noise.

The scorer that turns a trajectory into a pass/fail is injected, so this axis can
run over ground-truth outcomes (to validate the statistics) or over a judge's
verdicts (to study a real pipeline end to end). Whatever the scorer, outcomes are
stored per trial.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from ..stats import ModelComparison, compare_models, pass_at_k, pass_hat_k
from ..types import Trajectory


@dataclass(frozen=True)
class CellStats:
    model: str
    task_id: str
    n_trials: int
    passes: int
    pass_rate: float
    pass_at_1: float
    pass_at_k: float
    pass_hat_k: float
    k: int

    def to_json(self) -> dict[str, object]:
        return {
            "model": self.model,
            "task_id": self.task_id,
            "n_trials": self.n_trials,
            "passes": self.passes,
            "pass_rate": self.pass_rate,
            "pass_at_1": self.pass_at_1,
            "pass_at_k": self.pass_at_k,
            "pass_hat_k": self.pass_hat_k,
            "k": self.k,
        }


@dataclass(frozen=True)
class VarianceReport:
    models: list[str]
    cells: list[CellStats]
    comparisons: list[ModelComparison]
    single_run_unreliable_cells: list[str]  # cells where a single run could report either outcome

    def to_json(self) -> dict[str, object]:
        return {
            "models": self.models,
            "cells": [c.to_json() for c in self.cells],
            "comparisons": [c.to_json() for c in self.comparisons],
            "single_run_unreliable_cells": self.single_run_unreliable_cells,
            "n_indistinguishable_pairs": sum(1 for c in self.comparisons if not c.distinguishable),
        }


def collect_outcomes(
    trajectories: list[Trajectory], scorer: Callable[[Trajectory], bool]
) -> dict[str, dict[str, list[bool]]]:
    """Return outcomes[model][task_id] = [pass, fail, ...] ordered by trial."""
    grouped: dict[str, dict[str, list[tuple[int, bool]]]] = defaultdict(lambda: defaultdict(list))
    for t in trajectories:
        grouped[t.model][t.task_id].append((t.trial, scorer(t)))
    out: dict[str, dict[str, list[bool]]] = {}
    for model in sorted(grouped):
        out[model] = {}
        for task in sorted(grouped[model]):
            trials = [v for _, v in sorted(grouped[model][task])]
            out[model][task] = trials
    return out


def analyze(
    outcomes: dict[str, dict[str, list[bool]]],
    k: int | None = None,
    alpha: float = 0.05,
    reps: int = 5000,
) -> VarianceReport:
    models = sorted(outcomes)
    cells: list[CellStats] = []
    unreliable: list[str] = []
    for model in models:
        for task in sorted(outcomes[model]):
            trials = outcomes[model][task]
            n = len(trials)
            kk = k if k is not None else n
            kk = min(kk, n)
            passes = sum(1 for t in trials if t)
            rate = passes / n if n else float("nan")
            cell = CellStats(
                model=model,
                task_id=task,
                n_trials=n,
                passes=passes,
                pass_rate=rate,
                pass_at_1=rate,
                pass_at_k=pass_at_k(trials, kk),
                pass_hat_k=pass_hat_k(trials, kk),
                k=kk,
            )
            cells.append(cell)
            if 0 < passes < n:
                unreliable.append(f"{model}/{task}")

    comparisons: list[ModelComparison] = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            comparisons.append(
                compare_models(
                    models[i],
                    models[j],
                    outcomes[models[i]],
                    outcomes[models[j]],
                    reps=reps,
                    alpha=alpha,
                )
            )
    return VarianceReport(
        models=models,
        cells=cells,
        comparisons=comparisons,
        single_run_unreliable_cells=sorted(unreliable),
    )

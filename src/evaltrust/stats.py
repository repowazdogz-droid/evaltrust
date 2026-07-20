"""Deterministic statistics.

Everything here is seeded (default :data:`SEED`) so bootstrap and permutation
results recompute byte-identically. No global RNG state is touched; each routine
constructs its own ``numpy.random.Generator``.

The design bias is toward *refusing to claim a difference*: comparisons return a
``distinguishable`` verdict that is true only when two independent criteria agree
(a permutation test rejects the null AND a bootstrap CI on the effect excludes
zero). "We cannot tell them apart" is a legitimate, first-class result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEED = 20260720  # part of the reproducibility contract; changing it changes digests.


# --------------------------------------------------------------------------- #
# Agreement between a judge and gold.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Confusion:
    tp: int  # gold pass, judge pass
    fp: int  # gold fail, judge pass  (judge too lenient)
    fn: int  # gold pass, judge fail  (judge too strict)
    tn: int  # gold fail, judge fail

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    def to_json(self) -> dict[str, int]:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn, "n": self.n}


def confusion(gold: list[bool], pred: list[bool]) -> Confusion:
    if len(gold) != len(pred):
        raise ValueError("gold and pred must be the same length")
    tp = fp = fn = tn = 0
    for g, p in zip(gold, pred):
        if g and p:
            tp += 1
        elif not g and p:
            fp += 1
        elif g and not p:
            fn += 1
        else:
            tn += 1
    return Confusion(tp, fp, fn, tn)


def raw_agreement(gold: list[bool], pred: list[bool]) -> float:
    if not gold:
        return float("nan")
    return sum(1 for g, p in zip(gold, pred) if g == p) / len(gold)


@dataclass(frozen=True)
class Kappa:
    value: float
    defined: bool
    note: str = ""

    def to_json(self) -> dict[str, object]:
        return {"value": self.value, "defined": self.defined, "note": self.note}


def cohen_kappa(gold: list[bool], pred: list[bool]) -> Kappa:
    """Cohen's kappa for two binary raters (gold, judge).

    Kappa is undefined when expected agreement is 1 (a rater used one category
    for everything). We flag that rather than silently returning a misleading
    value — a degenerate judge should read as *undefined*, not *perfect*.
    """
    n = len(gold)
    if n == 0:
        return Kappa(float("nan"), False, "empty")
    c = confusion(gold, pred)
    po = (c.tp + c.tn) / n
    p_gold_pos = (c.tp + c.fn) / n
    p_pred_pos = (c.tp + c.fp) / n
    pe = p_gold_pos * p_pred_pos + (1 - p_gold_pos) * (1 - p_pred_pos)
    if abs(1 - pe) < 1e-12:
        # No chance-variation to correct for. Report the raw agreement direction.
        return Kappa(1.0 if po >= 1.0 else 0.0, False,
                     "expected agreement == 1 (a rater is constant); kappa undefined")
    return Kappa((po - pe) / (1 - pe), True)


def _bootstrap_indices(rng: np.random.Generator, n: int, reps: int) -> np.ndarray:
    return rng.integers(0, n, size=(reps, n))


def bootstrap_ci_kappa(
    gold: list[bool], pred: list[bool], reps: int = 5000, alpha: float = 0.05, seed: int = SEED
) -> tuple[float, float]:
    """Percentile bootstrap CI for kappa, resampling paired (gold, pred) items."""
    n = len(gold)
    if n == 0:
        return (float("nan"), float("nan"))
    g = np.array(gold, dtype=bool)
    p = np.array(pred, dtype=bool)
    rng = np.random.default_rng(seed)
    idx = _bootstrap_indices(rng, n, reps)
    vals = np.empty(reps, dtype=float)
    for i in range(reps):
        gi = g[idx[i]].tolist()
        pi = p[idx[i]].tolist()
        k = cohen_kappa(gi, pi)
        vals[i] = k.value if k.defined else np.nan
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return (float("nan"), float("nan"))
    lo = float(np.percentile(vals, 100 * alpha / 2))
    hi = float(np.percentile(vals, 100 * (1 - alpha / 2)))
    return (lo, hi)


# --------------------------------------------------------------------------- #
# Variance-honest scoring.
# --------------------------------------------------------------------------- #
def pass_at_k(trials: list[bool], k: int) -> float:
    """Empirical probability that at least one of ``k`` sampled runs passes,
    using the unbiased estimator from the HumanEval / Codex literature.

    Given ``c`` passes out of ``n`` trials, pass@k = 1 - C(n-c, k)/C(n, k)."""
    n = len(trials)
    c = sum(1 for t in trials if t)
    if k > n:
        raise ValueError(f"k={k} exceeds available trials n={n}")
    if n - c < k:
        return 1.0
    # 1 - product_{i=0}^{k-1} (n-c-i)/(n-i)
    prod = 1.0
    for i in range(k):
        prod *= (n - c - i) / (n - i)
    return 1.0 - prod


def pass_hat_k(trials: list[bool], k: int) -> float:
    """pass^k (tau-bench): probability that *all* of k independent runs pass —
    the reliability-relevant metric. Unbiased estimator = C(c, k)/C(n, k)."""
    from math import comb

    n = len(trials)
    c = sum(1 for t in trials if t)
    if k > n:
        raise ValueError(f"k={k} exceeds available trials n={n}")
    denom = comb(n, k)
    if denom == 0:
        return float("nan")
    return comb(c, k) / denom


@dataclass(frozen=True)
class ModelComparison:
    model_a: str
    model_b: str
    rate_a: float
    rate_b: float
    diff: float                 # rate_a - rate_b (overall pass rate)
    ci_low: float               # bootstrap CI on diff
    ci_high: float
    p_value: float              # within-task label-permutation test
    alpha: float
    distinguishable: bool       # requires BOTH: p<alpha AND 0 not in CI
    n_tasks: int
    n_trials_per_cell: int

    def to_json(self) -> dict[str, object]:
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "rate_a": self.rate_a,
            "rate_b": self.rate_b,
            "diff": self.diff,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p_value": self.p_value,
            "alpha": self.alpha,
            "distinguishable": self.distinguishable,
            "n_tasks": self.n_tasks,
            "n_trials_per_cell": self.n_trials_per_cell,
        }


def compare_models(
    model_a: str,
    model_b: str,
    trials_a: dict[str, list[bool]],
    trials_b: dict[str, list[bool]],
    reps: int = 5000,
    alpha: float = 0.05,
    seed: int = SEED,
) -> ModelComparison:
    """Compare two models on per-task per-trial outcomes.

    ``trials_a[task] = [pass, fail, ...]`` over k repeated runs. The comparison
    is *paired by task* and uses two independent tests:

    * a hierarchical bootstrap (resample tasks, then resample trials within task)
      for a CI on the overall pass-rate difference, and
    * a within-task label-permutation test (swap the A/B label per task) for a
      p-value.

    ``distinguishable`` is true only if the permutation test rejects the null AND
    the bootstrap CI excludes zero. Otherwise the honest verdict is: we cannot
    tell these models apart at this sample size.
    """
    tasks = sorted(set(trials_a) & set(trials_b))
    if not tasks:
        raise ValueError("no shared tasks between the two models")
    ka = {t: np.array(trials_a[t], dtype=bool) for t in tasks}
    kb = {t: np.array(trials_b[t], dtype=bool) for t in tasks}
    n_trials = min(min(len(v) for v in ka.values()), min(len(v) for v in kb.values()))

    def overall_rate(cells: dict[str, np.ndarray]) -> float:
        flat = np.concatenate([cells[t] for t in tasks])
        return float(flat.mean())

    rate_a = overall_rate(ka)
    rate_b = overall_rate(kb)
    diff = rate_a - rate_b

    rng = np.random.default_rng(seed)

    # Hierarchical bootstrap CI on the difference.
    boot = np.empty(reps, dtype=float)
    task_arr = np.array(tasks)
    for i in range(reps):
        sampled_tasks = task_arr[rng.integers(0, len(tasks), size=len(tasks))]
        a_vals = []
        b_vals = []
        for t in sampled_tasks:
            a = ka[t]
            b = kb[t]
            a_vals.append(a[rng.integers(0, len(a), size=len(a))])
            b_vals.append(b[rng.integers(0, len(b), size=len(b))])
        boot[i] = np.concatenate(a_vals).mean() - np.concatenate(b_vals).mean()
    ci_low = float(np.percentile(boot, 100 * alpha / 2))
    ci_high = float(np.percentile(boot, 100 * (1 - alpha / 2)))

    # Within-task label-permutation test (two-sided) on |diff|.
    perm_rng = np.random.default_rng(seed + 1)
    obs = abs(diff)
    count = 0
    for _ in range(reps):
        a_vals = []
        b_vals = []
        for t in tasks:
            if perm_rng.integers(0, 2):
                a_vals.append(kb[t])
                b_vals.append(ka[t])
            else:
                a_vals.append(ka[t])
                b_vals.append(kb[t])
        d = abs(np.concatenate(a_vals).mean() - np.concatenate(b_vals).mean())
        if d >= obs - 1e-12:
            count += 1
    p_value = (count + 1) / (reps + 1)  # add-one for a valid Monte-Carlo p-value

    distinguishable = (p_value < alpha) and not (ci_low <= 0.0 <= ci_high)
    return ModelComparison(
        model_a=model_a,
        model_b=model_b,
        rate_a=rate_a,
        rate_b=rate_b,
        diff=diff,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        alpha=alpha,
        distinguishable=distinguishable,
        n_tasks=len(tasks),
        n_trials_per_cell=n_trials,
    )

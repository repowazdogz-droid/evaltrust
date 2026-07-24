"""Pair-level statistics: the forced component, the free component, and the floor.

Implements the decomposition derived in pre-registration §1. For binary verdicts
against binary truth, with ``a_i``/``b_i`` the two judges' correctness indicators:

    P_agree = 2*E[a*b] + 1 - accA - accB
    P_agree >= accA + accB - 1                       (hard algebraic floor)
    excess  = P_agree - P_indep = 2*Cov(a, b)        (the free component)

``excess`` is the judges' error correlation up to a factor of 2, and is the only
part of agreement that is not pinned by the two accuracies. ``phi`` normalises it.

Every function here is pure and deterministic over its inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class PairStats:
    judge_a: str
    judge_b: str
    n: int
    acc_a: float
    acc_b: float
    mean_acc: float
    raw_agreement: float
    kappa: float
    kappa_defined: bool
    p_indep: float          # agreement predicted by the two accuracies if errors were independent
    excess: float           # raw_agreement - p_indep  == 2*Cov(a,b)
    phi: float              # error correlation; nan if either judge is degenerate
    phi_defined: bool
    floor: float            # max(0, 2*mean_acc - 1); agreement cannot go below this
    ceiling: float          # 1 - |acc_a - acc_b|
    slack: float            # raw_agreement - floor  (how much room the algebra left)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _kappa(x: np.ndarray, y: np.ndarray) -> tuple[float, bool]:
    """Cohen's kappa between two raters' *verdicts* (not against gold)."""
    po = float((x == y).mean())
    px, py = float(x.mean()), float(y.mean())
    pe = px * py + (1 - px) * (1 - py)
    if abs(1 - pe) < 1e-12:
        return (1.0 if po >= 1.0 else 0.0), False
    return (po - pe) / (1 - pe), True


def pair_stats(judge_a: str, judge_b: str,
               verdict_a: Sequence[bool], verdict_b: Sequence[bool],
               truth: Sequence[bool]) -> PairStats:
    va = np.asarray(verdict_a, dtype=bool)
    vb = np.asarray(verdict_b, dtype=bool)
    t = np.asarray(truth, dtype=bool)
    if not (len(va) == len(vb) == len(t)):
        raise ValueError("verdicts and truth must be the same length")
    n = len(t)
    if n == 0:
        raise ValueError("empty item set")

    a = (va == t)          # judge A correct on item i
    b = (vb == t)
    acc_a, acc_b = float(a.mean()), float(b.mean())
    mean_acc = (acc_a + acc_b) / 2

    po = float((va == vb).mean())
    kap, kap_ok = _kappa(va, vb)

    p_indep = acc_a * acc_b + (1 - acc_a) * (1 - acc_b)
    excess = po - p_indep

    # phi = Cov(a,b)/sqrt(Var(a)Var(b)); undefined if a judge is perfect or
    # perfectly wrong on this set (zero variance in its correctness).
    va_, vb_ = a.var(), b.var()
    if va_ < 1e-12 or vb_ < 1e-12:
        phi, phi_ok = float("nan"), False
    else:
        phi = float(np.mean((a - acc_a) * (b - acc_b)) / np.sqrt(va_ * vb_))
        phi_ok = True

    floor = max(0.0, 2 * mean_acc - 1)
    return PairStats(
        judge_a=judge_a, judge_b=judge_b, n=n,
        acc_a=acc_a, acc_b=acc_b, mean_acc=mean_acc,
        raw_agreement=po, kappa=kap, kappa_defined=kap_ok,
        p_indep=p_indep, excess=excess, phi=phi, phi_defined=phi_ok,
        floor=floor, ceiling=1 - abs(acc_a - acc_b), slack=po - floor,
    )


@dataclass(frozen=True)
class JudgeStats:
    judge: str
    n: int
    accuracy: float
    fp_rate: float          # judge PASS where truth FAIL  (too lenient)
    fn_rate: float          # judge FAIL where truth PASS  (too strict)
    n_fp: int
    n_fn: int
    bias: float             # (FP - FN)/(FP + FN); +1 lenient, -1 strict
    bias_defined: bool
    n_unparsed: int         # dropped before these stats were computed
    n_error: int

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def judge_stats(judge: str, verdicts: Sequence[bool], truth: Sequence[bool],
                n_unparsed: int = 0, n_error: int = 0) -> JudgeStats:
    v = np.asarray(verdicts, dtype=bool)
    t = np.asarray(truth, dtype=bool)
    n = len(t)
    n_fp = int(((~t) & v).sum())
    n_fn = int((t & (~v)).sum())
    n_neg = int((~t).sum())
    n_pos = int(t.sum())
    denom = n_fp + n_fn
    return JudgeStats(
        judge=judge, n=n, accuracy=float((v == t).mean()),
        fp_rate=(n_fp / n_neg) if n_neg else float("nan"),
        fn_rate=(n_fn / n_pos) if n_pos else float("nan"),
        n_fp=n_fp, n_fn=n_fn,
        bias=((n_fp - n_fn) / denom) if denom else 0.0,
        bias_defined=denom > 0,
        n_unparsed=n_unparsed, n_error=n_error,
    )


# --------------------------------------------------------------------------- #
# Inference that respects the dependence between pairs (pre-registration §6).
# The 190 pairs are functions of only 20 judges, so resampling PAIRS would be
# anti-conservative. These resample JUDGES.
# --------------------------------------------------------------------------- #
def judge_level_bootstrap(
    judges: Sequence[str],
    stat_fn,
    reps: int = 5000,
    alpha: float = 0.05,
    seed: int = 20260721,
) -> tuple[float, float, float]:
    """Bootstrap a pair-level statistic by resampling JUDGES with replacement.

    ``stat_fn(judge_subset) -> float`` recomputes the statistic over all pairs
    formed within the resampled judge set. Returns (point, lo, hi).
    """
    rng = np.random.default_rng(seed)
    js = list(judges)
    point = stat_fn(js)
    vals = []
    for _ in range(reps):
        sample = [js[i] for i in rng.integers(0, len(js), size=len(js))]
        if len(set(sample)) < 2:
            continue
        v = stat_fn(sample)
        if v == v:                      # skip nan
            vals.append(v)
    if not vals:
        return point, float("nan"), float("nan")
    arr = np.asarray(vals)
    return (point,
            float(np.percentile(arr, 100 * alpha / 2)),
            float(np.percentile(arr, 100 * (1 - alpha / 2))))


def permutation_test_groups(
    values: Sequence[float],
    group: Sequence[bool],
    reps: int = 10000,
    seed: int = 20260721,
) -> tuple[float, float]:
    """Two-sided permutation test on the difference in means between groups.

    Returns (observed_difference, p_value). Labels are permuted, so this is valid
    under exchangeability of the group labels.
    """
    v = np.asarray(values, dtype=float)
    g = np.asarray(group, dtype=bool)
    ok = ~np.isnan(v)
    v, g = v[ok], g[ok]
    if g.sum() == 0 or (~g).sum() == 0:
        return float("nan"), float("nan")
    # Canonicalise input order before the seeded shuffle. The permutation draws
    # are seeded, so the Monte Carlo estimate depends on the order rows arrive
    # in, and JSON/dict load order is not guaranteed identical across machines.
    # Sorting makes the p-value byte-reproducible from a clean clone.
    order = np.lexsort((g.astype(int), v))
    v, g = v[order], g[order]
    obs = float(v[g].mean() - v[~g].mean())
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(reps):
        perm = rng.permutation(g)
        d = v[perm].mean() - v[~perm].mean()
        if abs(d) >= abs(obs) - 1e-12:
            count += 1
    return obs, (count + 1) / (reps + 1)


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    xa, ya = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(xa) | np.isnan(ya))
    if ok.sum() < 3:
        return float("nan")
    xa, ya = xa[ok], ya[ok]
    if xa.std() < 1e-12 or ya.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(xa, ya)[0, 1])


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    xa, ya = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(xa) | np.isnan(ya))
    if ok.sum() < 3:
        return float("nan")
    return pearson(_rank(xa[ok]), _rank(ya[ok]))


def _rank(a: np.ndarray) -> np.ndarray:
    order = a.argsort()
    ranks = np.empty(len(a), float)
    ranks[order] = np.arange(len(a), dtype=float)
    # average ties
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]

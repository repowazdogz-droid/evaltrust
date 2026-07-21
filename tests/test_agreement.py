"""Controls and invariants for the agreement/accuracy experiments.

These are the tests that make a null result mean something. If the estimator
cannot recover an error correlation that is definitely present (control 1), or
cannot reproduce the algebra derived in pre-registration §1 (control 2), then a
measured phi near zero would carry no information at all.
"""
from __future__ import annotations

import numpy as np
import pytest

from evaltrust.agreement.analysis import relationship
from evaltrust.agreement.pairs import pair_stats, judge_stats
from evaltrust.agreement.roster import (GENERATORS, JUDGES, assert_disjoint,
                                        same_base, same_vendor)

SEED = 20260721


def synth_pair(n: int, acc_a: float, acc_b: float, phi: float, seed: int = SEED):
    """Two judges with given accuracies and a given correlation between their
    correctness indicators. Built from the exact 2x2 joint table."""
    rng = np.random.default_rng(seed)
    pa, pb = acc_a, acc_b
    p11 = pa * pb + phi * np.sqrt(pa * (1 - pa) * pb * (1 - pb))
    p10, p01 = pa - p11, pb - p11
    p00 = 1 - p11 - p10 - p01
    probs = np.array([p11, p10, p01, p00])
    assert (probs > -1e-9).all(), f"infeasible phi={phi} for accs {acc_a},{acc_b}"
    probs = np.clip(probs, 0, None); probs /= probs.sum()
    cell = rng.choice(4, size=n, p=probs)
    a = np.isin(cell, [0, 1])          # judge A correct
    b = np.isin(cell, [0, 2])          # judge B correct
    truth = rng.random(n) < 0.5
    va = np.where(a, truth, ~truth)
    vb = np.where(b, truth, ~truth)
    return va.tolist(), vb.tolist(), truth.tolist()


# --------------------------------------------------------------------------- #
# Control 1 (pre-registration §8.1) -- POSITIVE: recover an injected correlation.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("target", [0.0, 0.2, 0.4, 0.6])
def test_phi_recovery(target: float) -> None:
    va, vb, t = synth_pair(20000, 0.80, 0.75, target)
    ps = pair_stats("A", "B", va, vb, t)
    assert ps.phi_defined
    assert abs(ps.phi - target) < 0.03, f"target {target}, got {ps.phi}"


def test_excess_equals_twice_covariance() -> None:
    """The identity excess == 2*Cov(a,b) from pre-registration §1."""
    va, vb, t = synth_pair(20000, 0.82, 0.68, 0.35)
    ps = pair_stats("A", "B", va, vb, t)
    a = np.array(va) == np.array(t)
    b = np.array(vb) == np.array(t)
    cov = float(np.mean((a - a.mean()) * (b - b.mean())))
    assert abs(ps.excess - 2 * cov) < 1e-9


# --------------------------------------------------------------------------- #
# Control 2 (pre-registration §8.2) -- the algebra, confirmed empirically.
# --------------------------------------------------------------------------- #
def test_agreement_floor_never_violated() -> None:
    """P_agree >= accA + accB - 1, over a wide sweep. This is the constraint that
    makes the naive corr(kappa, accuracy) headline uninformative."""
    rng = np.random.default_rng(SEED)
    worst = 1.0
    for i in range(300):
        aa, ab = rng.uniform(0.45, 0.99, 2)
        phi = rng.uniform(-0.2, 0.8)
        try:
            va, vb, t = synth_pair(2000, float(aa), float(ab), float(phi), seed=SEED + i)
        except AssertionError:
            continue                      # infeasible (phi, marginals) combination
        ps = pair_stats("A", "B", va, vb, t)
        worst = min(worst, ps.raw_agreement - (ps.acc_a + ps.acc_b - 1))
    assert worst >= -1e-12, f"floor violated by {worst}"


def test_independent_errors_force_kappa_accuracy_correlation() -> None:
    """With phi = 0 everywhere, corr(kappa, mean accuracy) is near +1.

    This is the null model, and it is why a NULL correlation would be evidence of
    correlated errors rather than evidence that agreement fails as a proxy.
    """
    rng = np.random.default_rng(SEED)
    kaps, accs = [], []
    for i in range(120):
        aa, ab = rng.uniform(0.55, 0.95, 2)
        va, vb, t = synth_pair(1500, float(aa), float(ab), 0.0, seed=SEED + i)
        ps = pair_stats("A", "B", va, vb, t)
        kaps.append(ps.kappa); accs.append(ps.mean_acc)
    r = float(np.corrcoef(kaps, accs)[0, 1])
    assert r > 0.85, f"expected the algebra to force a strong correlation, got {r}"


def test_correlated_errors_break_that_correlation() -> None:
    """With phi varying widely, the same correlation collapses -- the mechanism
    by which agreement stops tracking accuracy."""
    rng = np.random.default_rng(SEED + 7)
    kaps, accs = [], []
    for i in range(120):
        aa, ab = rng.uniform(0.55, 0.95, 2)
        phi = rng.uniform(0.0, 0.75)
        try:
            va, vb, t = synth_pair(1500, float(aa), float(ab), float(phi), seed=SEED + i)
        except AssertionError:
            continue
        ps = pair_stats("A", "B", va, vb, t)
        kaps.append(ps.kappa); accs.append(ps.mean_acc)
    r = float(np.corrcoef(kaps, accs)[0, 1])
    assert r < 0.85, f"correlated errors should weaken the coupling, got r={r}"


# --------------------------------------------------------------------------- #
# Contamination constraint (pre-registration §4)
# --------------------------------------------------------------------------- #
def test_generator_judge_disjoint() -> None:
    assert_disjoint()
    j = {x.api_model for x in JUDGES}
    g = {x.api_model for x in GENERATORS}
    assert not (j & g)


def test_lineage_unknown_is_not_false() -> None:
    """same_base returns None for closed models -- never False. Recording an
    unknown as a negative observation would silently invent evidence."""
    anth = [m for m in JUDGES if m.vendor == "anthropic"]
    assert same_base(anth[0], anth[1]) is None
    assert same_vendor(anth[0], anth[1]) is True
    qwen3 = [m for m in JUDGES if m.base == "qwen3"]
    assert same_base(qwen3[0], qwen3[1]) is True


def test_deepseek_r1_is_coded_qwen_lineage() -> None:
    """The R1 32B distill is a Qwen2.5 finetune; coding it by vendor would be wrong."""
    r1 = next(m for m in JUDGES if m.name == "deepseek-r1-32b")
    coder = next(m for m in JUDGES if m.name == "qwen2.5-coder-14b")
    assert r1.base == "qwen2.5"
    assert same_base(r1, coder) is True
    assert same_vendor(r1, coder) is False        # deepseek vs alibaba
    assert relationship("deepseek-r1-32b", "qwen2.5-coder-14b") == "SAME_BASE"


# --------------------------------------------------------------------------- #
# Judge-level statistics
# --------------------------------------------------------------------------- #
def test_bias_direction() -> None:
    truth = [True] * 50 + [False] * 50
    lenient = [True] * 100                      # passes everything -> all FP
    strict = [False] * 100                      # fails everything -> all FN
    assert judge_stats("l", lenient, truth).bias == pytest.approx(1.0)
    assert judge_stats("s", strict, truth).bias == pytest.approx(-1.0)


def test_perfect_judge_phi_undefined_not_zero() -> None:
    """A judge with no errors has no error variance, so phi is UNDEFINED. It must
    not silently read as zero correlation."""
    truth = [True, False] * 50
    ps = pair_stats("perfect", "other", truth, [True] * 100, truth)
    assert not ps.phi_defined
    assert np.isnan(ps.phi)


def test_unparsed_verdicts_are_dropped_not_defaulted() -> None:
    from evaltrust.agreement.verdicts import parse_verdict
    assert parse_verdict('{"correct": true}') is True
    assert parse_verdict('{"correct": false}') is False
    assert parse_verdict("I cannot determine this.") is None
    assert parse_verdict("") is None

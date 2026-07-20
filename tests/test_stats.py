from __future__ import annotations

import math

from evaltrust.stats import (
    cohen_kappa,
    compare_models,
    confusion,
    pass_at_k,
    pass_hat_k,
    raw_agreement,
)


def test_confusion_counts():
    c = confusion([True, True, False, False], [True, False, False, False])
    assert (c.tp, c.fp, c.fn, c.tn) == (1, 0, 1, 2)


def test_cohen_kappa_known_value():
    k = cohen_kappa([True, True, False, False], [True, False, False, False])
    assert k.defined
    assert math.isclose(k.value, 0.5, abs_tol=1e-9)


def test_kappa_undefined_only_when_expected_agreement_is_one():
    # Undefined requires BOTH raters constant on the same category (pe == 1).
    k = cohen_kappa([True, True, True, True], [True, True, True, True])
    assert not k.defined


def test_constant_judge_on_balanced_gold_is_defined_and_zero():
    # A constant judge is not "undefined" here; it is chance-level (kappa ~ 0),
    # which is exactly how an unreliable judge should read.
    k = cohen_kappa([True, False, True, False], [True, True, True, True])
    assert k.defined
    assert math.isclose(k.value, 0.0, abs_tol=1e-9)


def test_raw_agreement():
    assert raw_agreement([True, False, True], [True, False, False]) == 2 / 3


def test_pass_at_k_and_hat_k():
    trials = [True, True, False, False, False]  # c=2, n=5
    assert math.isclose(pass_at_k(trials, 2), 0.7, abs_tol=1e-9)
    assert math.isclose(pass_hat_k(trials, 2), 0.1, abs_tol=1e-9)
    assert pass_at_k(trials, 1) == 2 / 5


def test_compare_models_negative_control_identical():
    # Two models with identical outcomes must NOT be distinguishable.
    a = {"t1": [True, False, True, False], "t2": [True, True, False, False]}
    b = {"t1": [True, False, True, False], "t2": [True, True, False, False]}
    cmp = compare_models("a", "b", a, b, reps=2000)
    assert cmp.diff == 0.0
    assert not cmp.distinguishable
    assert cmp.ci_low <= 0.0 <= cmp.ci_high


def test_compare_models_negative_control_small_noise():
    # A small, noise-level gap at small N must read as NOT distinguishable —
    # this is the "fake difference that is actually noise" control.
    a = {"t1": [True, True, True, False, False], "t2": [True, True, False, False, False],
         "t3": [True, True, True, False, False]}
    b = {"t1": [True, True, False, False, False], "t2": [True, True, True, False, False],
         "t3": [True, True, False, False, False]}
    cmp = compare_models("a", "b", a, b, reps=3000)
    assert not cmp.distinguishable


def test_compare_models_positive_control_large_gap():
    # A model that always passes vs one that always fails must be distinguishable.
    # NOTE: the paired within-task sign-flip test has min two-sided p = 2/2**n_tasks,
    # so >=6 tasks are needed to reach p<0.05 even for a perfect separation. That
    # granularity floor is a real property of the test, encoded here with 8 tasks.
    a = {f"t{i}": [True] * 6 for i in range(8)}
    b = {f"t{i}": [False] * 6 for i in range(8)}
    cmp = compare_models("a", "b", a, b, reps=2000)
    assert cmp.distinguishable
    assert cmp.p_value < 0.05
    assert not (cmp.ci_low <= 0.0 <= cmp.ci_high)


def test_compare_models_is_deterministic():
    a = {"t1": [True, False, True, True, False], "t2": [True, True, False, True, False]}
    b = {"t1": [False, True, False, False, True], "t2": [True, False, False, True, False]}
    c1 = compare_models("a", "b", a, b, reps=1500)
    c2 = compare_models("a", "b", a, b, reps=1500)
    assert c1.to_json() == c2.to_json()

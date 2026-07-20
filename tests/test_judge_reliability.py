"""Axis-1 negative controls: the reliability detector must fire on known-bad
scoring and stay silent on good scoring."""

from __future__ import annotations

from evaltrust.axes.judge_reliability import profile_judge
from evaltrust.types import GoldLabel, JudgeVerdict, Provenance, StressCategory

CATS = [
    StressCategory.EXACT, StressCategory.PARAPHRASE, StressCategory.VERBOSE,
    StressCategory.PLAUSIBLE_WRONG, StressCategory.EXACT, StressCategory.PARAPHRASE,
    StressCategory.PLAUSIBLE_WRONG, StressCategory.VERBOSE,
]
GOLD_PASS = [True, True, True, False, True, True, False, True]


def _gold():
    return {
        f"t{i}": GoldLabel(f"t{i}", GOLD_PASS[i], CATS[i], "annot", Provenance.HUMAN)
        for i in range(len(GOLD_PASS))
    }


def _verdicts(passes):
    return {
        f"t{i}": JudgeVerdict("j", f"t{i}", passes[i], Provenance.DETERMINISTIC)
        for i in range(len(passes))
    }


def test_good_judge_is_not_flagged():
    # A judge that matches gold everywhere: high kappa, no dominant failure.
    pr = profile_judge("good", _gold(), _verdicts(GOLD_PASS), kappa_ci_reps=1000)
    assert pr.kappa_defined
    assert pr.kappa > 0.99
    assert pr.dominant_failure_mode.startswith("none")


def test_broken_judge_is_flagged():
    # A judge that inverts gold: strongly negative kappa, dominant failure present.
    inverted = [not p for p in GOLD_PASS]
    pr = profile_judge("broken", _gold(), _verdicts(inverted), kappa_ci_reps=1000)
    assert pr.kappa_defined
    assert pr.kappa < 0.0
    assert not pr.dominant_failure_mode.startswith("none")


def test_paraphrase_blind_judge_localizes_failure_to_paraphrase():
    # A judge correct everywhere EXCEPT it fails all paraphrase items (like substring).
    preds = list(GOLD_PASS)
    for i, cat in enumerate(CATS):
        if cat == StressCategory.PARAPHRASE:
            preds[i] = False  # wrongly fail paraphrase
    pr = profile_judge("paraphrase_blind", _gold(), _verdicts(preds), kappa_ci_reps=1000)
    assert "paraphrase" in pr.dominant_failure_mode
    assert "false FAIL" in pr.dominant_failure_mode


def test_constant_judge_is_flagged_as_chance_level():
    # A judge that passes everything is not "undefined" on this balanced-ish gold;
    # it is chance-level (kappa ~ 0) and must read as unreliable, with its blind
    # spot localized to the plausible-wrong items it wrongly passes.
    always_pass = [True] * len(GOLD_PASS)
    pr = profile_judge("constant", _gold(), _verdicts(always_pass), kappa_ci_reps=500)
    assert pr.kappa_defined
    assert pr.kappa < 0.2
    assert "plausible_wrong" in pr.dominant_failure_mode
    assert "false PASS" in pr.dominant_failure_mode

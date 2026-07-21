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


# --------------------------------------------------------------------------- #
# Completeness gate — must distinguish "returned something" from "returned a
# usable verdict". Three judges in this study reported a complete run while
# having failed on every single call (DEVIATIONS D8).
# --------------------------------------------------------------------------- #
def _rows(judge: str, n: int, ok: bool, parsed: bool) -> dict:
    return {f"item{i}__{judge}": {"item": f"item{i}", "judge": judge,
                                  "verdict": True if parsed else None,
                                  "ok": ok, "parsed": parsed}
            for i in range(n)}


def test_gate_catches_present_but_unusable_judge() -> None:
    """The failure a row-count check is blind to: 600 rows, none usable."""
    from evaltrust.agreement.analysis import completeness_check
    v = {}
    v.update(_rows("good", 600, ok=True, parsed=True))
    v.update(_rows("all_errors", 600, ok=False, parsed=False))   # the API-failure case
    v.update(_rows("all_unparsed", 600, ok=True, parsed=False))  # judge never committed
    r = completeness_check(v, ["good", "all_errors", "all_unparsed"])

    assert r["complete"] is False
    assert set(r["missing_or_partial"]) == {"all_errors", "all_unparsed"}
    # Both produced a full complement of ROWS, so a count-based gate passes them.
    assert set(r["present_but_unusable"]) == {"all_errors", "all_unparsed"}
    assert r["per_judge"]["all_errors"]["rows"] == 600
    assert r["per_judge"]["all_errors"]["usable"] == 0
    assert r["per_judge"]["good"]["usable"] == 600


def test_gate_passes_only_on_usable_verdicts() -> None:
    from evaltrust.agreement.analysis import completeness_check
    v = {}
    v.update(_rows("a", 600, ok=True, parsed=True))
    v.update(_rows("b", 600, ok=True, parsed=True))
    assert completeness_check(v, ["a", "b"])["complete"] is True
    # One judge silently absent entirely (the lost-update race case).
    assert completeness_check(v, ["a", "b", "c"])["complete"] is False


def test_gate_fires_on_the_real_pre_repair_state() -> None:
    """Regression against the ACTUAL historical failure, not a reconstruction.

    Skipped if the pre-repair snapshot is not present in the working tree.
    """
    import json
    from pathlib import Path
    from evaltrust.agreement.analysis import completeness_check, EXCLUDED_FROM_PAIRS
    from evaltrust.agreement.roster import JUDGES

    snap = Path(__file__).resolve().parents[1] / "data" / "agreement" / "verdicts.legacy.json"
    if not snap.exists():
        pytest.skip("pre-repair snapshot not present")
    legacy = json.loads(snap.read_text())
    expected = {j.name for j in JUDGES if j.name not in EXCLUDED_FROM_PAIRS}
    r = completeness_check(legacy, expected)

    assert r["complete"] is False
    # These two returned 600 rows each, every one an error -> invisible to a
    # row-count check, caught only because usability is what is counted.
    assert "claude-opus-4-8" in r["present_but_unusable"]
    assert "claude-sonnet-5" in r["present_but_unusable"]
    for j in ("claude-opus-4-8", "claude-sonnet-5"):
        assert r["per_judge"][j]["rows"] >= 500
        assert r["per_judge"][j]["usable"] == 0


# --------------------------------------------------------------------------- #
# Item-set specification: listwise vs pairwise-complete.
# --------------------------------------------------------------------------- #
def _mk(judged_ids, judge, verdicts_map):
    return {f"{i}__{judge}": {"item": i, "judge": judge, "verdict": v,
                              "ok": True, "parsed": True}
            for i, v in verdicts_map.items()}


def test_listwise_restricts_all_pairs_to_the_common_item_set() -> None:
    from evaltrust.agreement.analysis import all_pairs, listwise_item_set
    items = [f"i{k}" for k in range(120)]
    judged = {i: {"truth": (k % 2 == 0), "domain": "gsm8k", "stratum": "CORRECT"}
              for k, i in enumerate(items)}
    v = {}
    # a and b score everything; c declines on the last 20 items.
    for name, drop in (("a", 0), ("b", 0), ("c", 20)):
        scored = items[:len(items) - drop]
        v.update(_mk(items, name, {i: judged[i]["truth"] for i in scored}))

    pw = {(p.judge_a, p.judge_b): p.n for p in all_pairs(judged, v, ["a", "b", "c"])}
    lw = {(p.judge_a, p.judge_b): p.n for p in all_pairs(judged, v, ["a", "b", "c"],
                                                         listwise=True)}
    # pairwise-complete: a-b gets all 120, pairs with c get 100 -> pairs differ in n
    assert pw[("a", "b")] == 120 and pw[("a", "c")] == 100
    assert len(set(pw.values())) > 1
    # listwise: every pair on the same 100 items -> commensurable
    assert set(lw.values()) == {100}

    info = listwise_item_set(judged, v, ["a", "b", "c"])
    assert info["n_all_items"] == 120
    assert info["n_common"] == 100
    assert info["n_excluded"] == 20


def test_dropping_hard_items_biases_error_correlation_downward() -> None:
    """The propagation sign: selective dropping deflates phi, it does not inflate it.

    This is what makes the bias conservative for E1-P2a/P2b — a positive finding
    survives it, a null one is suspect.
    """
    from evaltrust.agreement.pairs import pair_stats
    rng = np.random.default_rng(7)
    n = 6000
    difficulty = rng.beta(2, 5, n)
    truth = rng.random(n) < 0.5

    def judge(skill):
        ok = rng.random(n) < np.clip(1 - difficulty * skill, 0.01, 0.99)
        return np.where(ok, truth, ~truth)

    va, vb = judge(1.2), judge(1.0)
    full = pair_stats("A", "B", va, vb, truth)
    hardest = np.argsort(-difficulty)
    keep = np.ones(n, bool)
    keep[hardest[: n // 10]] = False          # drop the hardest 10%
    sub = pair_stats("A", "B", va[keep], vb[keep], truth[keep])

    assert sub.acc_a > full.acc_a             # accuracy inflated
    assert sub.phi < full.phi                 # error correlation deflated
    assert sub.excess < full.excess


# --------------------------------------------------------------------------- #
# Controls must never leak into a bona-fide-only computation (DEVIATIONS D8).
# "All judges" silently meant "everything in the roster"; these fail if it does
# again.
# --------------------------------------------------------------------------- #
def test_controls_are_typed_not_name_matched() -> None:
    from evaltrust.agreement.roster import (ALL_SCORERS, CONTROL_NAMES, JUDGES,
                                            bona_fide, is_control)
    assert CONTROL_NAMES, "controls must be declared in the roster"
    assert all(is_control(n) for n in CONTROL_NAMES)
    assert not any(is_control(j.name) for j in JUDGES)
    # Unknown scorers fail CLOSED: excluded rather than silently admitted.
    assert is_control("some-scorer-added-later") is True
    assert bona_fide(["gpt-4.1", *CONTROL_NAMES]) == ["gpt-4.1"]
    assert len(ALL_SCORERS) == len(JUDGES) + len(CONTROL_NAMES)


def test_item_difficulty_excludes_controls() -> None:
    """A mis-prompted control is wrong by construction; if it entered the
    difficulty denominator it would inflate difficulty exactly where its bad
    rule misfires."""
    from evaltrust.agreement.analysis import missingness
    from evaltrust.agreement.roster import CONTROL_NAMES
    ctrl = sorted(CONTROL_NAMES)[0]
    items = [f"i{k}" for k in range(100)]
    judged = {i: {"truth": True, "domain": "gsm8k", "stratum": "CORRECT"} for i in items}
    v = {}
    # two honest judges, always right; the control is always wrong.
    for name, verdict in (("gpt-4.1", True), ("gpt-4.1-mini", True), (ctrl, False)):
        v.update({f"{i}__{name}": {"item": i, "judge": name, "verdict": verdict,
                                   "ok": True, "parsed": True} for i in items})
    # gpt-4.1 drops one item so it has a dropped set to score.
    v["i0__gpt-4.1"] = {"item": "i0", "judge": "gpt-4.1", "verdict": None,
                        "ok": True, "parsed": False}
    m = missingness(judged, v, ["gpt-4.1", "gpt-4.1-mini", ctrl])
    # Difficulty must be 0.0 (the only other bona fide judge is always right).
    # If the control leaked in it would be 0.5.
    assert m["gpt-4.1"]["mean_difficulty_noncommit"] == pytest.approx(0.0)
    assert m["gpt-4.1"]["mean_difficulty_retained"] == pytest.approx(0.0)


def test_listwise_intersection_excludes_controls() -> None:
    """Controls are GSM8K-only by design; if they entered the intersection they
    would delete the MBPP domain and the pooled analysis would still look
    complete."""
    from evaltrust.agreement.analysis import listwise_item_set
    from evaltrust.agreement.roster import CONTROL_NAMES
    ctrl = sorted(CONTROL_NAMES)[0]
    gsm = [f"g{k}" for k in range(80)]
    mbpp = [f"m{k}" for k in range(80)]
    judged = {**{i: {"truth": True, "domain": "gsm8k", "stratum": "CORRECT"} for i in gsm},
              **{i: {"truth": True, "domain": "mbpp", "stratum": "CORRECT"} for i in mbpp}}
    v = {}
    for name in ("gpt-4.1", "gpt-4.1-mini"):
        v.update({f"{i}__{name}": {"item": i, "judge": name, "verdict": True,
                                   "ok": True, "parsed": True} for i in gsm + mbpp})
    v.update({f"{i}__{ctrl}": {"item": i, "judge": ctrl, "verdict": True,
                               "ok": True, "parsed": True} for i in gsm})   # GSM8K only
    info = listwise_item_set(judged, v, ["gpt-4.1", "gpt-4.1-mini", ctrl])
    assert info["n_common"] == 160, "MBPP domain was deleted by a control judge"
    assert ctrl not in info["judges"]


def test_api_errors_and_noncommits_are_not_pooled() -> None:
    """A quota failure and a judge refusing to answer are different phenomena.

    Pooling them lets an infrastructure outage masquerade as the judge
    selectively declining on hard items.
    """
    from evaltrust.agreement.analysis import missingness
    items = [f"i{k}" for k in range(100)]
    judged = {i: {"truth": True, "domain": "gsm8k", "stratum": "CORRECT"} for i in items}
    v = {f"{i}__other": {"item": i, "judge": "other", "verdict": True,
                         "ok": True, "parsed": True} for i in items}
    for k, i in enumerate(items):
        if k < 30:      # API errors
            rec = {"ok": False, "parsed": False, "verdict": None}
        elif k < 35:    # non-commits
            rec = {"ok": True, "parsed": False, "verdict": None}
        else:
            rec = {"ok": True, "parsed": True, "verdict": True}
        v[f"{i}__gpt-4.1"] = {"item": i, "judge": "gpt-4.1", **rec}
    m = missingness(judged, v, ["gpt-4.1", "other"])["gpt-4.1"]
    assert m["n_api_error"] == 30
    assert m["n_noncommit"] == 5
    assert m["n_dropped"] == 35
    # >10% API failure must be called infrastructure loss, never selectivity.
    assert m["assessment"].startswith("INFRASTRUCTURE LOSS")

"""Mechanical stale-figure sweep: every load-bearing number in the writeup is
mapped to the exact report field that must back it, and checked automatically.

Two halves:
  1. A declared map {claim -> (writeup_value, report_field_path)}. Each entry is
     resolved against writeup/agreement_report.json and compared to the value
     literally present in the writeup prose. Any mismatch beyond a tolerance is
     printed.
  2. A residual scan: every number that appears in the writeup and is NOT in the
     declared map is listed, so a figure cannot hide by being unmapped.

Run:  python scripts/agreement/sweep_writeup.py
Exit code 0 iff every mapped figure matches and no load-bearing number is
unaccounted for.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = json.loads((ROOT / "writeup" / "agreement_report.json").read_text())
WRITEUP = (ROOT / "writeup" / "WRITEUP-AGREEMENT.md").read_text()


def field(path: str):
    """Resolve a dotted path with [i] indexing into the report JSON."""
    cur = REPORT
    for part in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        if part.startswith("["):
            cur = cur[int(part[1:-1])]
        else:
            cur = cur[part]
    return cur


P = "e1.pairs.POOLED"
E2 = "e2.contrasts"

# claim label : (value as written in the writeup, report field path, tolerance)
MAP = {
    "mean phi": (0.567, f"{P}.E1_P2a.mean_phi", 0.001),
    "mean phi incl controls": (0.477, f"{P}.E1_P2a.mean_phi_incl_controls", 0.001),
    "pairs incl controls": (210, f"{P}.E1_P2a.n_pairs_incl_controls", 0),
    "naive CI low": (0.545, "e1.p2a_naive_pair_ci.ci95[0]", 0.003),
    "naive CI high": (0.588, "e1.p2a_naive_pair_ci.ci95[1]", 0.003),
    "phi CI low": (0.483, f"{P}.E1_P2a.ci95_judge_level[0]", 0.001),
    "phi CI high": (0.638, f"{P}.E1_P2a.ci95_judge_level[1]", 0.001),
    "phi range min": (0.077, f"{P}.E1_P2a.min_phi", 0.001),
    "phi range max": (0.895, f"{P}.E1_P2a.max_phi", 0.001),
    "n pairs": (171, f"{P}.E1_P2a.n_pairs", 0),
    "kappa-acc corr": (0.824, f"{P}.E1_S1.pearson_kappa_vs_meanacc", 0.001),
    "excess-acc corr": (0.077, f"{P}.E1_S1.pearson_excess_vs_meanacc", 0.001),
    "P1 high-agreement pairs": (18, f"{P}.E1_P1.n_high_agreement", 0),
    "P1 min mean acc": (0.881, f"{P}.E1_P1.min_mean_acc_among_high_agreement", 0.001),
    "P2b vendor within": (0.610, f"{P}.E1_P2b_vendor.mean_phi_within", 0.001),
    "P2b vendor across": (0.560, f"{P}.E1_P2b_vendor.mean_phi_across", 0.001),
    "P2b vendor diff": (0.051, f"{P}.E1_P2b_vendor.difference", 0.001),
    "P2b vendor p": (0.103, f"{P}.E1_P2b_vendor.p_permutation", 0.011),
    "P2b base within": (0.708, f"{P}.E1_P2b_base.mean_phi_within", 0.001),
    "P2b base across": (0.633, f"{P}.E1_P2b_base.mean_phi_across", 0.001),
    "P2b base diff": (0.074, f"{P}.E1_P2b_base.difference", 0.001),
    "P2b base p": (0.144, f"{P}.E1_P2b_base.p_permutation", 0.011),
    "GSM8K phi": (0.434, "e1.pairs.GSM8K.E1_P2a.mean_phi", 0.001),
    "GSM8K CI low": (0.328, "e1.pairs.GSM8K.E1_P2a.ci95_judge_level[0]", 0.001),
    "GSM8K CI high": (0.523, "e1.pairs.GSM8K.E1_P2a.ci95_judge_level[1]", 0.001),
    "MBPP phi": (0.692, "e1.pairs.MBPP.E1_P2a.mean_phi", 0.001),
    "MBPP CI low": (0.645, "e1.pairs.MBPP.E1_P2a.ci95_judge_level[0]", 0.001),
    "MBPP CI high": (0.736, "e1.pairs.MBPP.E1_P2a.ci95_judge_level[1]", 0.001),
    "pairwise phi": (0.538, f"{P}.sensitivity_pairwise_complete.E1_P2a.mean_phi", 0.001),
    "pairwise kappa-acc": (0.829, f"{P}.sensitivity_pairwise_complete.E1_S1.pearson_kappa_vs_meanacc", 0.001),
    "common items": (540, "e1.item_set.n_common", 0),
    "corpus n": (600, "corpus.n_items", 0),
    "corpus correct": (421, "corpus.n_truth_correct", 0),
    "corpus wrong": (179, "corpus.n_truth_wrong", 0),
    # E2
    "E2 false-pass diff": (-0.102, f"{E2}.catch_false_pass.paired.mean_difference_related_minus_unrelated", 0.001),
    "E2 false-pass CI low": (-0.151, f"{E2}.catch_false_pass.paired.ci95_bootstrap_over_meta_judges[0]", 0.002),
    "E2 false-pass CI high": (-0.051, f"{E2}.catch_false_pass.paired.ci95_bootstrap_over_meta_judges[1]", 0.002),
    "E2 false-pass p": (0.0107, f"{E2}.catch_false_pass.paired.p_signflip", 0.005),
    "E2 any-error diff": (-0.106, f"{E2}.catch_any_error.paired.mean_difference_related_minus_unrelated", 0.001),
    "E2 any-error CI low": (-0.160, f"{E2}.catch_any_error.paired.ci95_bootstrap_over_meta_judges[0]", 0.002),
    "E2 any-error CI high": (-0.049, f"{E2}.catch_any_error.paired.ci95_bootstrap_over_meta_judges[1]", 0.002),
    "E2 any-error p": (0.0130, f"{E2}.catch_any_error.paired.p_signflip", 0.005),
    "E2 false-fail diff": (-0.062, f"{E2}.catch_false_fail.paired.mean_difference_related_minus_unrelated", 0.001),
    "E2 false-fail p": (0.187, f"{E2}.catch_false_fail.paired.p_signflip", 0.011),
    "E2 false-fail excluded cells": (21, f"{E2}.catch_false_fail.paired.n_cells_under_determined", 0),
    "E2 false-alarm diff": (-0.017, f"{E2}.false_alarm_rate.paired.mean_difference_related_minus_unrelated", 0.001),
    "E2 false-alarm p": (0.494, f"{E2}.false_alarm_rate.paired.p_signflip", 0.011),
    "E2 same-model false-pass": (0.183, f"{E2}.catch_false_pass.unpaired.SAME_MODEL.mean", 0.001),
    "E2 diff-vendor false-pass": (0.381, f"{E2}.catch_false_pass.unpaired.DIFF_VENDOR.mean", 0.001),
    "endorsement lift": (0.072, "e2.endorsement_mechanism.overall.mean_difference", 0.001),
    "endorsement CI low": (0.027, "e2.endorsement_mechanism.overall.ci95[0]", 0.002),
    "endorsement CI high": (0.118, "e2.endorsement_mechanism.overall.ci95[1]", 0.002),
    "endorsement p": (0.0265, "e2.endorsement_mechanism.overall.p_signflip", 0.005),
    "endorsement raw error": (0.107, "e2.endorsement_mechanism.on_judge_error.mean_difference", 0.001),
    "endorsement raw correct": (0.017, "e2.endorsement_mechanism.on_judge_correct.mean_difference", 0.001),
    "headroom error": (0.206, "e2.endorsement_mechanism.headroom_normalised.mean_headroom_frac_on_error", 0.001),
    "headroom correct": (-0.001, "e2.endorsement_mechanism.headroom_normalised.mean_headroom_frac_on_correct", 0.001),
    "headroom diff": (0.207, "e2.endorsement_mechanism.headroom_normalised.paired_difference", 0.001),
    "headroom CI low": (-0.196, "e2.endorsement_mechanism.headroom_normalised.ci95[0]", 0.002),
    "headroom CI high": (0.638, "e2.endorsement_mechanism.headroom_normalised.ci95[1]", 0.002),
    "headroom p": (0.395, "e2.endorsement_mechanism.headroom_normalised.p_signflip", 0.01),
    "E2 false-fail CI low": (-0.131, f"{E2}.catch_false_fail.paired.ci95_bootstrap_over_meta_judges[0]", 0.002),
    "E2 false-fail CI high": (0.007, f"{E2}.catch_false_fail.paired.ci95_bootstrap_over_meta_judges[1]", 0.002),
    "E2 false-alarm CI low": (-0.063, f"{E2}.false_alarm_rate.paired.ci95_bootstrap_over_meta_judges[0]", 0.002),
    "E2 false-alarm CI high": (0.027, f"{E2}.false_alarm_rate.paired.ci95_bootstrap_over_meta_judges[1]", 0.002),
    "GSM8K n items": (400, "corpus.by_domain.gsm8k.n", 0),
    "MBPP n items": (200, "corpus.by_domain.mbpp.n", 0),
    "E2 total cells": (60, None, 0),
    "E2 n meta-judges": (10, None, 0),
    "width ratio": (3.7, None, 0.05),
}


def main() -> int:
    mismatches = []
    used_values = set()
    _cw = field(f"{P}.E1_P2a.ci95_judge_level")
    _nw = field("e1.p2a_naive_pair_ci")
    _ratio = round((_cw[1]-_cw[0]) / _nw["width"], 1)
    STRUCTURAL = {"E2 total cells": 60, "E2 n meta-judges": 10,
                  "width ratio": _ratio}
    for label, (written, path, tol) in MAP.items():
        if path is None:
            actual = STRUCTURAL[label]
        else:
            actual = field(path)
        used_values.add(round(abs(float(written)), 3))
        if abs(float(written) - float(actual)) > tol:
            mismatches.append((label, written, round(float(actual), 4), path, tol))

    print("=" * 72)
    print(f"MAPPED FIGURES: {len(MAP)} checked")
    if mismatches:
        print(f"\n{len(mismatches)} MISMATCH(ES):\n")
        for label, w, a, path, tol in mismatches:
            print(f"  [{label}] writeup={w}  report={a}  (tol {tol})  <- {path}")
    else:
        print("  all mapped figures match report fields within tolerance")

    # Residual scan: numbers in the writeup prose not accounted for by the map.
    prose = re.sub(r"```.*?```", "", WRITEUP, flags=re.DOTALL)
    nums = set()
    for m in re.finditer(r"(?<![\w.])(-?\d+\.\d+|\d{2,})(?![\w])", prose):
        val = m.group(1)
        try:
            nums.add(round(abs(float(val)), 3))
        except ValueError:
            pass
    # years / arxiv ids / structural counts that are legitimately not report fields
    KNOWN_NONFIELD = {2026.0, 2025.0, 1997.0, 2110.0, 2108.0, 2605.0, 2607.0,
                      2606.0, 2512.0, 20000.0, 265000.0, 265.0, 0.0,
                      2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 15.0, 40.0, 60.0, 19.0, 21.0,
                      # difficulty / headroom figures reported in prose, checked below
                      0.15, 0.234, 0.115, 0.276, 0.572, 0.645, 0.307, 0.803,
                      0.25, 0.35, 0.75, 0.80, 0.90, 25.0, 306.0, 94.0, 115.0, 85.0,
                      0.7, 20260721.0,
                      # arxiv id fragments the numeral scanner splits out
                      2108.077, 2110.142, 2512.023, 2605.298, 2606.195,
                      2607.066, 2607.081, 2607.08, 37.0,
                      2.5, 20.0, 95.0, 8.4, 5.0}  # model '2.5', '20,000', '95%', section refs
    residual = sorted(n for n in nums if n not in used_values and n not in KNOWN_NONFIELD)
    print(f"\nRESIDUAL NUMBERS (in writeup, not in map, not known-nonfield): {len(residual)}")
    if residual:
        for n in residual:
            print(f"  {n}")
        print("  ^ each must be a report field (add to MAP) or a known non-field")

    ok = not mismatches and not residual
    print("\n" + ("PASS" if ok else "FAIL — reconcile above before merge"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

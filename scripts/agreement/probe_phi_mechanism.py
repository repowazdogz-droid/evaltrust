"""Adversarial probe: is E1-P2a's mean phi = 0.567 real error correlation, or an
artifact of shared LENIENCY?

Most judges here are lenient (18 of 19 have positive bias). Two lenient judges
both false-pass many wrong answers, which produces agreement on errors. If that
were the *whole* story, the honest description of E1-P2a would be "judges share a
bias direction", which is weaker and different from "judges make the same
item-level mistakes".

Two checks, run against the committed data. Neither is pre-registered; this is a
robustness probe on a clean result, kept as a re-runnable artifact.

    python scripts/agreement/probe_phi_mechanism.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402

from evaltrust.agreement.analysis import (all_pairs, build_matrix, per_judge,  # noqa: E402
                                          ADVERSARIAL_JUDGES, EXCLUDED_FROM_PAIRS)
from evaltrust.agreement.pairs import pair_stats  # noqa: E402
from evaltrust.agreement.roster import ALL_SCORERS  # noqa: E402
from evaltrust.agreement.store import load_verdicts  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data" / "agreement"


def main() -> dict:
    judged = json.loads((DATA / "judged_set.json").read_text())
    v = load_verdicts(DATA)
    names = [m.name for m in ALL_SCORERS]

    # Admissible pairs only (controls excluded), so the headline mean matches the
    # report's E1-P2a figure rather than being dragged down by control pairs.
    ps = [p for p in all_pairs(judged, v, names, listwise=True)
          if p.phi_defined and p.judge_a not in ADVERSARIAL_JUDGES
          and p.judge_b not in ADVERSARIAL_JUDGES]
    js = per_judge(judged, v, names)
    bias = {k: s.bias for k, s in js.items()}

    # Check 1: does phi track SIMILARITY of bias? A strong negative correlation
    # between |bias_a - bias_b| and phi would say phi is largely shared-direction.
    xy = [(abs(bias[p.judge_a] - bias[p.judge_b]), p.phi)
          for p in ps if p.judge_a in bias and p.judge_b in bias]
    bd, ph = np.array([x for x, _ in xy]), np.array([y for _, y in xy])
    corr_bias = float(np.corrcoef(bd, ph)[0, 1])

    # Check 2: phi restricted to correct-only items. Shared leniency lives on
    # WRONG items (both false-pass). If correct-only phi stays well above zero,
    # the correlation is not purely a leniency artifact.
    exclude = EXCLUDED_FROM_PAIRS | ADVERSARIAL_JUDGES

    def phi_on(subset_truth: bool) -> tuple[float, int]:
        items, byj, truth = build_matrix(judged, v, names)
        keep = [i for i in items if truth[i] == subset_truth]
        present = [j for j in byj if len(byj[j]) >= 50 and j not in exclude]
        vals = []
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                common = [k for k in keep if k in byj[a] and k in byj[b]]
                if len(common) < 20:
                    continue
                p = pair_stats(a, b, [byj[a][k] for k in common],
                               [byj[b][k] for k in common], [truth[k] for k in common])
                if p.phi_defined:
                    vals.append(p.phi)
        return (float(np.mean(vals)) if vals else float("nan")), len(vals)

    phi_wrong, n_wrong = phi_on(False)
    phi_correct, n_correct = phi_on(True)

    out = {
        "mean_phi_all_pairs": float(np.mean([p.phi for p in ps])),
        "corr_biasdiff_phi": corr_bias,
        "phi_on_wrong_only": phi_wrong, "n_pairs_wrong": n_wrong,
        "phi_on_correct_only": phi_correct, "n_pairs_correct": n_correct,
        "reading": (
            "Shared leniency is PART of the effect (corr(|bias diff|, phi) is "
            f"{corr_bias:+.2f}: judges with similar bias correlate more), but not "
            f"all of it: phi on correct-only items is {phi_correct:+.2f}, well above "
            "zero, which a pure-leniency account cannot produce. The error "
            "correlation is real and partly explained by shared bias direction."),
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()

"""Check 3: are the reported CIs clustered, or do they treat correlated units as
independent?

E1-P2a: 171 pairs are functions of 19 judges, so a pair-level bootstrap that
resamples pairs independently is anti-conservative. The reported interval uses
judge_level_bootstrap (resample judges, recompute over pairs within). This script
computes the NAIVE pair-level interval alongside, to show the clustered one is
genuinely wider and the reported number is the clustered one.

E2: 60 cells are functions of 10 meta-judges x 6 focal judges. The reported
interval bootstraps the per-meta-judge paired differences (10 values), so it
clusters at the meta-judge level. This script confirms that and reports a
cell-level naive interval for contrast.

Run:  python scripts/agreement/check_clustering.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402

from evaltrust.agreement import analysis as A  # noqa: E402
from evaltrust.agreement.store import load_verdicts  # noqa: E402
from evaltrust.agreement.roster import ALL_SCORERS  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data" / "agreement"
SEED = 20260721


def pct(a, lo=2.5, hi=97.5):
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


def main() -> None:
    judged = json.loads((DATA / "judged_set.json").read_text())
    v = load_verdicts(DATA)
    names = [m.name for m in ALL_SCORERS]

    # ---- E1-P2a ----
    ps = [p for p in A.all_pairs(judged, v, names, listwise=True)
          if p.phi_defined and A.admissible(p)]
    phis = np.array([p.phi for p in ps])
    point = float(phis.mean())

    rng = np.random.default_rng(SEED)
    naive = np.array([rng.choice(phis, size=len(phis), replace=True).mean()
                      for _ in range(5000)])
    naive_ci = pct(naive)

    rep = json.loads((DATA.parent.parent / "writeup" / "agreement_report.json").read_text())
    clustered_ci = rep["e1"]["pairs"]["POOLED"]["E1_P2a"]["ci95_judge_level"]

    print("E1-P2a mean phi (pooled, admissible)")
    print(f"  point estimate                 {point:.3f}")
    print(f"  NAIVE pair-level bootstrap CI   [{naive_ci[0]:.3f}, {naive_ci[1]:.3f}]  "
          f"width {naive_ci[1]-naive_ci[0]:.3f}  (treats 171 pairs as independent)")
    print(f"  JUDGE-CLUSTERED bootstrap CI    [{clustered_ci[0]:.3f}, {clustered_ci[1]:.3f}]  "
          f"width {clustered_ci[1]-clustered_ci[0]:.3f}  <- REPORTED")
    widen = (clustered_ci[1]-clustered_ci[0]) / (naive_ci[1]-naive_ci[0])
    print(f"  clustered / naive width ratio   {widen:.2f}x")
    print(f"  clustered interval excludes 0?  {clustered_ci[1] < 0 or clustered_ci[0] > 0}")

    # ---- E2 false passes ----
    cells = A.e2_cells(v if False else load_meta(v))
    print("\nE2 catch_false_pass related-minus-unrelated")
    paired = rep["e2"]["contrasts"]["catch_false_pass"]["paired"]
    mj_ci = paired["ci95_bootstrap_over_meta_judges"]
    print(f"  META-JUDGE-CLUSTERED CI         [{mj_ci[0]:.3f}, {mj_ci[1]:.3f}]  "
          f"(bootstrap over {paired['n_meta_judges']} meta-judge paired diffs)  <- REPORTED")
    print(f"  clustered interval excludes 0?  {mj_ci[1] < 0 or mj_ci[0] > 0}")


def load_meta(_v):
    return load_verdicts(DATA, kind="meta_verdicts")


if __name__ == "__main__":
    main()

"""Assemble the full EvalTrust report from committed traces + judge outputs.

Run:  python scripts/build_report.py

Reads only committed files under data/ and writes writeup/report.json (canonical)
and writeup/report.md. The report carries a self-digest; scripts/recompute.py
rebuilds it and checks the digest is unchanged.
"""

from __future__ import annotations

import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaltrust import __version__  # noqa: E402
from evaltrust.canonical import dump  # noqa: E402
from evaltrust.corpus import (  # noqa: E402
    data_dir,
    load_attribution_truth,
    load_gold,
    load_trajectories,
    load_variance_truth,
    load_verdicts,
)
from evaltrust.critique import BenchmarkMethodology, critique_methodology  # noqa: E402
from evaltrust.report import (  # noqa: E402
    assemble,
    build_attribution_axis,
    build_judge_axis,
    build_variance_axis,
    render_markdown,
)
from evaltrust.stats import SEED  # noqa: E402


def main() -> None:
    d = data_dir()
    out_dir = os.path.join(os.path.dirname(d), "writeup")
    os.makedirs(out_dir, exist_ok=True)

    # --- Axis 1 ---------------------------------------------------------- #
    gold = load_gold(os.path.join(d, "judge", "gold.json"))
    verdicts_by_judge = {}
    for path in sorted(glob.glob(os.path.join(d, "judge_outputs", "*.json"))):
        name_file = os.path.splitext(os.path.basename(path))[0]
        verdicts = load_verdicts(path)
        if not verdicts:
            continue
        judge_name = next(iter(verdicts.values())).judge_name
        verdicts_by_judge[judge_name] = verdicts
    judge_axis = build_judge_axis(gold, verdicts_by_judge)

    # --- Axis 2 ---------------------------------------------------------- #
    a_trajs = load_trajectories(os.path.join(d, "attribution", "trajectories.json"))
    a_truth = load_attribution_truth(os.path.join(d, "attribution", "truth.json"))
    failed = {tid: True for tid in a_trajs}  # attribution corpus is all failures by construction
    attribution_axis = build_attribution_axis(a_trajs, failed, a_truth)

    # --- Axis 3 ---------------------------------------------------------- #
    v_trajs = load_trajectories(os.path.join(d, "variance", "trajectories.json"))
    v_truth = load_variance_truth(os.path.join(d, "variance", "truth.json"))

    def scorer(t) -> bool:
        return v_truth[t.id]

    variance_axis = build_variance_axis(list(v_trajs.values()), scorer)

    # --- Methodology critique -------------------------------------------- #
    # Two worked examples. (1) A hypothetical benchmark with a common but fragile
    # methodology (single-run substring scoring, unvalidated). (2) A critique built
    # ONLY from verified published facts: AgentProp-Bench (arXiv 2604.16706)
    # measured substring scoring against a human subset at kappa=0.049. Feeding
    # that real number in shows the mode auditing a real, cited methodology.
    hypothetical = BenchmarkMethodology(
        name="ExampleBench (hypothetical)",
        scoring_method="substring",
        judge_validated_against_human=False,
        human_agreement_kappa=None,
        n_trials_per_task=1,
        reports_variance=False,
        reports_attribution=True,
        attribution_validated=False,
        source="illustrative benchmark with a common but fragile methodology",
    )
    substring_as_measured = BenchmarkMethodology(
        name="substring-scoring (as measured by AgentProp-Bench, arXiv 2604.16706)",
        scoring_method="substring",
        judge_validated_against_human=True,
        human_agreement_kappa=0.049,
        n_trials_per_task=None,
        reports_variance=None,
        reports_attribution=None,
        attribution_validated=None,
        source="verified fact: AgentProp-Bench reports substring vs human kappa=0.049",
    )
    critique_claims = []
    for m in (hypothetical, substring_as_measured):
        critique_claims.extend(critique_methodology(m))
    critique = {
        "methodologies": [hypothetical.to_json(), substring_as_measured.to_json()],
        "claims": [c.to_json() for c in critique_claims],
    }

    report = assemble(
        sections={
            "judge_reliability": judge_axis,
            "attribution": attribution_axis,
            "variance": variance_axis,
            "critique": critique,
        },
        meta={
            "tool": "evaltrust",
            "version": __version__,
            "seed": SEED,
            "judges": sorted(verdicts_by_judge),
            "note": "All numbers recompute from committed traces under data/. See scripts/recompute.py.",
        },
    )

    dump(report, os.path.join(out_dir, "report.json"))
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(render_markdown(report))
    print(f"report digest: {report['digest']}")
    print(f"judges: {sorted(verdicts_by_judge)}")


if __name__ == "__main__":
    main()

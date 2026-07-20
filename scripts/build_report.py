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
from evaltrust.canonical import dump, load  # noqa: E402
from evaltrust.corpus import (  # noqa: E402
    data_dir,
    load_attribution_truth,
    load_gold,
    load_tasks,
    load_trajectories,
    load_variance_truth,
    load_verdicts,
)
from evaltrust.critique import BenchmarkMethodology, critique_methodology  # noqa: E402
from evaltrust.judges.numeric import matches  # noqa: E402
from evaltrust.report import (  # noqa: E402
    assemble,
    build_attribution_axis,
    build_judge_axis,
    build_real_judge_axis,
    build_variance_axis,
    render_markdown,
)
from evaltrust.stats import SEED  # noqa: E402
from evaltrust.types import Claim, Epistemic, GoldLabel, Provenance, StressCategory  # noqa: E402


def _load_real_gold(path: str) -> dict[str, GoldLabel]:
    """Adjudicated real labels: {tid: {"correct": bool, "note": str}} -> GoldLabels
    tagged ASSISTANT provenance (never 'human')."""
    out: dict[str, GoldLabel] = {}
    for tid, rec in load(path).items():
        out[tid] = GoldLabel(
            trajectory_id=tid,
            passed=bool(rec["correct"]),
            stress_category=StressCategory.NATURAL,
            annotator="assistant-adjudicator@claude",
            provenance=Provenance.ASSISTANT,
            notes=str(rec.get("note", "")),
        )
    return out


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

    # --- REAL axes (only if the real corpus has been generated) ---------- #
    real_sections: dict[str, dict] = {}
    real_dir = os.path.join(d, "real")
    adj_path = os.path.join(real_dir, "adjudicated.json")
    real_traj_path = os.path.join(real_dir, "trajectories.json")
    if os.path.exists(adj_path) and os.path.exists(real_traj_path):
        real_gold = _load_real_gold(adj_path)
        real_verdicts_by_judge = {}
        jo_dir = os.path.join(real_dir, "judge_outputs")
        if os.path.isdir(jo_dir):
            for path in sorted(glob.glob(os.path.join(jo_dir, "*.json"))):
                v = load_verdicts(path)
                if v:
                    real_verdicts_by_judge[next(iter(v.values())).judge_name] = v
        if real_verdicts_by_judge:
            real_sections["judge_reliability_real"] = build_real_judge_axis(
                real_gold, real_verdicts_by_judge
            )

        # Axis 3 real: numeric-oracle scorer over ALL real trajectories.
        real_trajs = load_trajectories(real_traj_path)
        real_answers = {k: float(v) for k, v in load(os.path.join(real_dir, "answers.json")).items()}

        def real_scorer(t) -> bool:
            return matches(t.final_answer, real_answers[t.task_id])

        real_var = build_variance_axis(list(real_trajs.values()), real_scorer)
        provenance_claim = Claim(
            text=("REAL variance: three local models (see meta.real_models) each run k times on 15 "
                  "GSM8K problems; per-trial outcomes scored by the numeric oracle (validated in axis-1 "
                  "REAL). This is genuine run-to-run model variance, not simulated."),
            status=Epistemic.OBSERVATION,
            evidence="raw model trajectories committed under data/real/trajectories.json",
        ).to_json()
        real_var["claims"] = [provenance_claim] + real_var["claims"]
        real_sections["variance_real"] = real_var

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

    sections = {
        "judge_reliability": judge_axis,
        "attribution": attribution_axis,
        "variance": variance_axis,
        "critique": critique,
    }
    sections.update(real_sections)

    real_models = []
    if os.path.exists(real_traj_path):
        real_models = sorted({t.model for t in load_trajectories(real_traj_path).values()})

    report = assemble(
        sections=sections,
        meta={
            "tool": "evaltrust",
            "version": __version__,
            "seed": SEED,
            "judges": sorted(verdicts_by_judge),
            "real_models": real_models,
            "real_corpus_present": bool(real_sections),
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

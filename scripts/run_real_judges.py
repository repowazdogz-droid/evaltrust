"""Run judges over the ADJUDICATED subset of the real GSM8K corpus (axis 1).

Run:  python scripts/run_real_judges.py [--models m1,m2,m3]

Judges: substring (does the gold number appear anywhere — the CoT-false-pass
heuristic), numeric_oracle (extract final answer, compare to the objective gold),
three local LLM judges, and their ensemble. Deterministic judges run on every
adjudicated trajectory; LLM judges call Ollama once each and their raw outputs are
committed (incremental, cache-reusing). Verdicts land in data/real/judge_outputs/.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaltrust.canonical import load  # noqa: E402
from evaltrust.corpus import (  # noqa: E402
    data_dir,
    load_tasks,
    load_trajectories,
    load_verdicts,
    save_verdicts,
)
from evaltrust.judges import OllamaJudge, SubstringJudge  # noqa: E402
from evaltrust.judges.ensemble import majority_vote  # noqa: E402
from evaltrust.judges.numeric import NumericMatchJudge  # noqa: E402
from evaltrust.types import JudgeVerdict  # noqa: E402

# Real-corpus LLM judge panel. hermes3 did not generate any answers; llama3 and
# gemma3 did, so 2/3 judges overlap with answer generators — a self-preference
# risk disclosed in the report's limitations.
DEFAULT_MODELS = ["llama3:latest", "gemma3:12b", "hermes3:8b"]


def _out(name: str) -> str:
    safe = name.replace(":", "_").replace("/", "_")
    return os.path.join(data_dir(), "real", "judge_outputs", f"{safe}.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    args = ap.parse_args()

    d = data_dir()
    os.makedirs(os.path.join(d, "real", "judge_outputs"), exist_ok=True)
    tasks = load_tasks(os.path.join(d, "real", "tasks.json"))
    trajs = load_trajectories(os.path.join(d, "real", "trajectories.json"))
    answers = {k: float(v) for k, v in load(os.path.join(d, "real", "answers.json")).items()}
    adjudicated = load(os.path.join(d, "real", "adjudicated.json"))
    subset = [trajs[tid] for tid in sorted(adjudicated) if tid in trajs]
    print(f"adjudicated subset: {len(subset)} trajectories")

    # Deterministic judges (run on the whole subset, recompute exactly).
    for judge in (SubstringJudge(), NumericMatchJudge(answers)):
        verdicts = [judge.judge(tasks[t.task_id], t) for t in subset]
        save_verdicts(verdicts, _out(judge.name))
        print(f"[deterministic] {judge.name}: {len(verdicts)} verdicts")

    # LLM judges (incremental).
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    llm_by_traj: dict[str, list[JudgeVerdict]] = {t.id: [] for t in subset}
    llm_names: list[str] = []
    for model in models:
        judge = OllamaJudge(model)
        path = _out(judge.name)
        existing = load_verdicts(path) if os.path.exists(path) else {}
        by_id = dict(existing)
        made = 0
        for t in subset:
            if t.id in by_id:
                continue
            v = judge.judge(tasks[t.task_id], t)
            by_id[t.id] = v
            made += 1
            print(f"[llm] {judge.name} {t.id} -> {'PASS' if v.passed else 'FAIL'}")
        verdicts = [by_id[t.id] for t in subset if t.id in by_id]
        for t in subset:
            if t.id in by_id:
                llm_by_traj[t.id].append(by_id[t.id])
        save_verdicts(verdicts, path)
        llm_names.append(judge.name)
        print(f"[llm] {judge.name}: {made} new, {len(verdicts)} total")

    if len(llm_names) >= 2:
        ens = [majority_vote(llm_by_traj[t.id], name="ensemble") for t in subset
               if len(llm_by_traj[t.id]) >= 2]
        save_verdicts(ens, _out("ensemble"))
        print(f"[ensemble] {len(ens)} verdicts")


if __name__ == "__main__":
    main()

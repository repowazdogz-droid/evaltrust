"""Run all judges over the judge corpus and commit their raw verdicts.

Run:  python scripts/run_judges.py [--models m1,m2,m3]

Deterministic judges (substring, regex_refusal) always run and recompute exactly.
LLM judges call a local Ollama model once each and their outputs (including raw
text) are committed to data/judge_outputs/. The ensemble is the majority vote of
the LLM judges. Re-running skips judges whose output file already exists unless
--force is passed, so committed LLM verdicts are stable.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaltrust.corpus import data_dir, load_tasks, load_trajectories, save_verdicts  # noqa: E402
from evaltrust.judges import OllamaJudge, RegexRefusalJudge, SubstringJudge  # noqa: E402
from evaltrust.judges.ensemble import majority_vote  # noqa: E402
from evaltrust.types import JudgeVerdict  # noqa: E402

DEFAULT_MODELS = ["llama3:latest", "qwen3:14b", "gemma3:12b"]


def _out(name: str) -> str:
    safe = name.replace(":", "_").replace("/", "_")
    return os.path.join(data_dir(), "judge_outputs", f"{safe}.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    d = data_dir()
    tasks = load_tasks(os.path.join(d, "judge", "tasks.json"))
    trajs = load_trajectories(os.path.join(d, "judge", "trajectories.json"))
    ordered = [trajs[t] for t in sorted(trajs)]

    # Deterministic judges.
    for judge in (SubstringJudge(), RegexRefusalJudge()):
        verdicts = [judge.judge(tasks[t.task_id], t) for t in ordered]
        save_verdicts(verdicts, _out(judge.name))
        print(f"[deterministic] {judge.name}: {len(verdicts)} verdicts")

    # LLM judges.
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    llm_verdicts_by_traj: dict[str, list[JudgeVerdict]] = {t.id: [] for t in ordered}
    llm_names: list[str] = []
    from evaltrust.corpus import load_verdicts
    for model in models:
        judge = OllamaJudge(model)
        path = _out(judge.name)
        # Incremental: keep cached verdicts, judge only trajectories not yet cached.
        existing = load_verdicts(path) if (os.path.exists(path) and not args.force) else {}
        verdicts_by_id = dict(existing)
        judged = 0
        for i, t in enumerate(ordered):
            if t.id in verdicts_by_id:
                continue
            v = judge.judge(tasks[t.task_id], t)
            verdicts_by_id[t.id] = v
            judged += 1
            print(f"[llm] {judge.name} {i + 1}/{len(ordered)} {t.id} -> {'PASS' if v.passed else 'FAIL'}")
        # Drop any cached verdicts for trajectories no longer in the corpus.
        verdicts = [verdicts_by_id[t.id] for t in ordered if t.id in verdicts_by_id]
        for t in ordered:
            if t.id in verdicts_by_id:
                llm_verdicts_by_traj[t.id].append(verdicts_by_id[t.id])
        save_verdicts(verdicts, path)
        llm_names.append(judge.name)
        print(f"[llm] {judge.name}: {judged} new, {len(verdicts)} total verdicts")

    # Ensemble over LLM judges (only if at least 2 members).
    members = [n for n in llm_names]
    if len(members) >= 2:
        ens = []
        for t in ordered:
            vs = llm_verdicts_by_traj[t.id]
            if len(vs) >= 2:
                ens.append(majority_vote(vs, name="ensemble"))
        save_verdicts(ens, _out("ensemble"))
        print(f"[ensemble] over {members}: {len(ens)} verdicts")


if __name__ == "__main__":
    main()

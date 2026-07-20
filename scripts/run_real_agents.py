"""Run real local models on the GSM8K task set and commit their raw trajectories.

Run:  python scripts/run_real_agents.py [--models m1,m2,m3] [--k 5]

Each (model, task) is run k times at temperature 0.7 with a per-trial seed, so the
committed trajectories carry GENUINE run-to-run variance — the raw material for a
variance-honest comparison of real models. Raw model output is preserved verbatim.

Generation is stochastic and happens once; the committed trajectories are what the
analysis layer reads. Re-running skips (model, task, trial) cells already present,
so the committed real corpus is stable. Regenerating from the models may differ —
that is exactly the variance the axis measures.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaltrust.canonical import load  # noqa: E402
from evaltrust.corpus import data_dir, load_tasks, save_trajectories  # noqa: E402
from evaltrust.types import Step, StepKind, Trajectory  # noqa: E402

# Three real local models with a genuine capability spread (weaker -> stronger on
# arithmetic word problems), so some pairs should be distinguishable and some not.
DEFAULT_MODELS = ["llama3:latest", "gemma3:12b", "qwen2.5-coder:14b"]
OLLAMA_URL = "http://localhost:11434/api/generate"

_PROMPT = (
    "Solve this grade-school math problem. Show brief working, then end with a "
    "line of exactly the form 'The answer is N.' where N is a number.\n\n"
    "Problem: {q}\n"
)


def _call(model: str, prompt: str, seed: int, timeout: float = 180.0) -> str:
    payload = json.dumps({
        "model": model, "prompt": prompt, "stream": False,
        "options": {"temperature": 0.7, "seed": seed},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return str(json.loads(resp.read().decode("utf-8")).get("response", ""))


def _safe(model: str) -> str:
    return model.replace(":", "_").replace("/", "_").replace(".", "-")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    d = data_dir()
    tasks = load_tasks(os.path.join(d, "real", "tasks.json"))
    path = os.path.join(d, "real", "trajectories.json")
    existing = {}
    if os.path.exists(path):
        existing = {t["id"]: t for t in load(path)}

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    by_id = dict(existing)
    made = 0

    def flush() -> None:
        ordered = [Trajectory.from_json(by_id[k]) for k in sorted(by_id)]
        save_trajectories(ordered, path)

    for model in models:
        for tid in sorted(tasks):
            for trial in range(args.k):
                traj_id = f"{tid}__{_safe(model)}__t{trial}"
                if traj_id in by_id:
                    continue
                prompt = _PROMPT.format(q=tasks[tid].prompt)
                try:
                    out = _call(model, prompt, seed=trial)
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    print(f"[error] {traj_id}: {exc}")
                    continue
                traj = Trajectory(
                    id=traj_id, task_id=tid, model=model, trial=trial,
                    final_answer=out, steps=(Step(0, StepKind.FINAL, out),),
                )
                by_id[traj_id] = traj.to_json()
                made += 1
                if made % 10 == 0:
                    print(f"[{made}] {traj_id}")
                    flush()  # persist incrementally so a crash never loses much

    flush()
    print(f"total real trajectories: {len(by_id)} (+{made} new) across {len(models)} models")


if __name__ == "__main__":
    main()

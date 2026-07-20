"""Emit the real-corpus subset to adjudicate, for human/assistant review.

Run:  python scripts/adjudicate_subset.py > scratch_adjudicate.json

Selects trial 0 of every (task, model) cell and prints, per trajectory, the
objective gold integer, the numeric oracle's extracted answer, and the tail of
the model's output. A reviewer reads these and writes data/real/adjudicated.json
as {trajectory_id: {"correct": bool, "note": str}}. Starting the review from the
oracle's guess is fine; the point of adjudication is to CATCH the cases the
oracle mis-extracts, which is why the full tail is shown.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaltrust.canonical import load  # noqa: E402
from evaltrust.corpus import data_dir, load_trajectories  # noqa: E402
from evaltrust.judges.numeric import extract_final_number  # noqa: E402


def main() -> None:
    d = data_dir()
    trajs = load_trajectories(os.path.join(d, "real", "trajectories.json"))
    answers = {k: float(v) for k, v in load(os.path.join(d, "real", "answers.json")).items()}
    rows = []
    for tid in sorted(trajs):
        t = trajs[tid]
        if t.trial != 0:
            continue
        gold = answers[t.task_id]
        got = extract_final_number(t.final_answer)
        rows.append({
            "trajectory_id": tid,
            "task_id": t.task_id,
            "model": t.model,
            "gold": gold,
            "oracle_extracted": got,
            "oracle_guess_correct": (got is not None and abs(got - gold) <= 1e-9),
            "tail": t.final_answer[-260:].replace("\n", " "),
        })
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

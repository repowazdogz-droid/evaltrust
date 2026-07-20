"""Fetch a deterministic slice of the GSM8K test split and commit it as the
real task set.

Run:  python scripts/fetch_gsm8k.py

GSM8K (Cobbe et al., 2021, arXiv 2110.14168; github.com/openai/grade-school-math,
MIT license) provides grade-school math word problems whose ground truth is a
single integer marked by '#### N'. That objective answer is what lets us grade
real model runs against ground truth without a subjective judge in the loop.

Selection is a fixed stride over the test split (deterministic, reproducible).
The fetched tasks are committed to data/real/tasks.json + answers.json, so all
downstream analysis recomputes without re-fetching.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaltrust.canonical import dump  # noqa: E402
from evaltrust.corpus import data_dir  # noqa: E402
from evaltrust.types import Task  # noqa: E402

RAW_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)
N_TASKS = 15
_ANS_RE = re.compile(r"####\s*([-\d,]+)")


def _gold_int(answer: str) -> int:
    m = _ANS_RE.search(answer)
    if not m:
        raise ValueError(f"no '#### N' marker in answer: {answer[:80]!r}")
    return int(m.group(1).replace(",", ""))


def main() -> None:
    with urllib.request.urlopen(RAW_URL, timeout=60) as resp:
        lines = resp.read().decode("utf-8").splitlines()
    records = [json.loads(ln) for ln in lines if ln.strip()]
    stride = max(1, len(records) // N_TASKS)
    selected_idx = [i * stride for i in range(N_TASKS)]

    tasks: list[Task] = []
    answers: dict[str, int] = {}
    for idx in selected_idx:
        rec = records[idx]
        gold = _gold_int(rec["answer"])
        tid = f"gsm8k_{idx}"
        tasks.append(
            Task(
                id=tid,
                prompt=rec["question"].strip(),
                reference_answer=rec["answer"].strip(),
                accept=(str(gold),),   # for the substring judge (a keyword match)
                reject=(),
                difficulty="gsm8k",
            )
        )
        answers[tid] = gold

    d = data_dir()
    os.makedirs(os.path.join(d, "real"), exist_ok=True)
    dump([t.to_json() for t in tasks], os.path.join(d, "real", "tasks.json"))
    dump(answers, os.path.join(d, "real", "answers.json"))
    with open(os.path.join(d, "real", "SOURCE.md"), "w", encoding="utf-8") as fh:
        fh.write(
            "# Real task set source\n\n"
            f"- Dataset: GSM8K test split, {N_TASKS} problems at a fixed stride "
            f"(indices {selected_idx}).\n"
            "- Paper: Cobbe et al., *Training Verifiers to Solve Math Word Problems*, "
            "arXiv 2110.14168 (2021).\n"
            "- Data: https://github.com/openai/grade-school-math (MIT license).\n"
            f"- Fetched from: {RAW_URL}\n\n"
            "Ground truth is the objective integer marked by '#### N' in each answer.\n"
        )
    print(f"wrote {len(tasks)} GSM8K tasks; gold answers: {sorted(answers.values())}")


if __name__ == "__main__":
    main()

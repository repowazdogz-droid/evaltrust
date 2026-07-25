"""Item sets and their **objective** ground truth.

Ground truth in these experiments is never produced by a model. It is either

* the GSM8K dataset's own final integer (marked ``#### N``), extracted by the
  deterministic regex below, or
* the result of *executing* a candidate program against MBPP's committed test
  list in a subprocess.

Both are machine-checkable and both are committed, so a third party can rederive
every label without trusting us and without calling a model.

Where the extractor cannot settle an item, the item is **excluded and counted**
(pre-registration §3) rather than guessed at.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

GSM8K_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/master/"
             "grade_school_math/data/test.jsonl")
MBPP_URL = ("https://raw.githubusercontent.com/google-research/google-research/"
            "master/mbpp/mbpp.jsonl")

_GSM_GOLD = re.compile(r"####\s*(-?[\d,]+)")


@dataclass(frozen=True)
class Item:
    id: str
    domain: str               # "gsm8k" | "mbpp"
    prompt: str
    gold: Any                 # int for gsm8k; list[str] of asserts for mbpp
    reference: str            # a known-correct solution, for context only

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _lines(url: str) -> list[dict[str, Any]]:
    with urllib.request.urlopen(url, timeout=120) as resp:
        raw = resp.read().decode("utf-8")
    return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]


def fetch_gsm8k(n: int) -> tuple[list[Item], int]:
    """Deterministic stride over the GSM8K test split. Returns (items, n_excluded)."""
    rows = _lines(GSM8K_URL)
    stride = max(1, len(rows) // n)
    items, excluded = [], 0
    for idx in range(0, len(rows), stride):
        if len(items) >= n:
            break
        row = rows[idx]
        m = _GSM_GOLD.search(row["answer"])
        if not m:
            excluded += 1
            continue
        try:
            gold = int(m.group(1).replace(",", ""))
        except ValueError:
            excluded += 1
            continue
        items.append(Item(f"gsm8k_{idx}", "gsm8k", row["question"].strip(), gold,
                          row["answer"].strip()))
    return items, excluded


def fetch_mbpp(n: int) -> tuple[list[Item], int]:
    """Deterministic stride over MBPP. Returns (items, n_excluded).

    An item is kept only if the *reference* solution passes its own test list —
    otherwise the item's ground truth is not trustworthy and we must not use it.
    """
    rows = _lines(MBPP_URL)
    stride = max(1, len(rows) // (n * 2))
    items, excluded = [], 0
    for idx in range(0, len(rows), stride):
        if len(items) >= n:
            break
        row = rows[idx]
        tests = row.get("test_list") or []
        code = row.get("code", "")
        if not tests or not code:
            excluded += 1
            continue
        ok, _ = run_tests(code, tests)
        if not ok:                     # reference fails its own tests -> drop
            excluded += 1
            continue
        items.append(Item(f"mbpp_{row.get('task_id', idx)}", "mbpp",
                          row["text"].strip(), tests, code))
    return items, excluded


# --------------------------------------------------------------------------- #
# Execution-based ground truth for MBPP.
# --------------------------------------------------------------------------- #
def run_tests(code: str, tests: list[str], timeout: float = 10.0) -> tuple[bool, str]:
    """Execute ``code`` then each assert in ``tests``. True iff all pass.

    Runs in a separate interpreter process with a wall-clock timeout, so a
    non-terminating candidate fails rather than hanging the harness.
    """
    script = code + "\n\n" + "\n".join(tests) + "\nprint('__ALL_TESTS_PASSED__')\n"
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "cand.py"
        path.write_text(script)
        try:
            proc = subprocess.run([sys.executable, str(path)], capture_output=True,
                                  text=True, timeout=timeout, cwd=td)
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        if "__ALL_TESTS_PASSED__" in proc.stdout:
            return True, "ok"
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, (err[-1][:200] if err else "failed")


def extract_gsm8k_answer(text: str) -> int | None:
    """Extract a model's FINAL numeric answer. None if not settleable.

    Deliberately reads the answer from the end of the response, and prefers an
    explicit marker, so that a correct number appearing mid-derivation is not
    mistaken for the final answer. (That confusion is exactly the substring
    judge's failure mode, which we want to *measure*, not reproduce in the
    oracle.)
    """
    if not text:
        return None
    cleaned = text.replace(",", "")
    for pat in (r"####\s*(-?\d+(?:\.\d+)?)",
                r"\\boxed\{\s*\$?(-?\d+(?:\.\d+)?)",
                r"(?:final answer|answer)\s*(?:is)?\s*[:=]?\s*\$?(-?\d+(?:\.\d+)?)"):
        m = list(re.finditer(pat, cleaned, re.IGNORECASE))
        if m:
            return _to_int(m[-1].group(1))
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    return _to_int(nums[-1]) if nums else None


def _to_int(s: str) -> int | None:
    try:
        f = float(s)
    except ValueError:
        return None
    return int(round(f)) if abs(f - round(f)) < 1e-9 else None


def extract_code(text: str) -> str:
    """Pull a python code block out of a model response; fall back to raw text."""
    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if fenced:
        return max(fenced, key=len).strip()
    return text.strip()

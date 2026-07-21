"""Verdict storage.

One file per judge, because judge runs happen concurrently (API judges and local
judges use different hardware and are deliberately run in parallel). A single
shared `verdicts.json` loses data: each process reads the file at start and
writes it at the end, so whichever finishes last silently clobbers the other's
judges. That happened once here — 600 `hermes3-8b` verdicts were overwritten by
a concurrent API run, and the completeness gate is what caught it.

Per-judge files make concurrent writes safe by construction rather than by
locking, and `load_verdicts` merges them back into the flat mapping the analysis
layer expects.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def verdict_dir(data: Path) -> Path:
    d = Path(data) / "verdicts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_judge_verdicts(data: Path, judge: str, records: dict[str, Any]) -> Path:
    """Write one judge's verdicts to its own file."""
    safe = judge.replace("/", "_").replace(":", "-")
    path = verdict_dir(data) / f"{safe}.json"
    path.write_text(json.dumps(records, indent=1, sort_keys=True))
    return path


def load_verdicts(data: Path) -> dict[str, Any]:
    """Merge every per-judge file (plus any legacy flat file) into one mapping."""
    out: dict[str, Any] = {}
    legacy = Path(data) / "verdicts.json"
    if legacy.exists():
        try:
            out.update(json.loads(legacy.read_text()))
        except json.JSONDecodeError:
            pass
    for path in sorted(verdict_dir(data).glob("*.json")):
        try:
            out.update(json.loads(path.read_text()))
        except json.JSONDecodeError:
            continue
    return out

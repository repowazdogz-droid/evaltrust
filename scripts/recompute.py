"""Independent recompute check — the reproducibility contract, enforced.

Run:  python scripts/recompute.py

Rebuilds the report from committed traces and compares its self-digest against
the committed writeup/report.json. Exit code 0 iff byte-identical. This is what
makes "every number recomputes" a checkable claim rather than a promise.
"""

from __future__ import annotations

import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaltrust.canonical import load  # noqa: E402


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    committed_path = os.path.join(root, "writeup", "report.json")
    if not os.path.exists(committed_path):
        print("no committed report found; run scripts/build_report.py first", file=sys.stderr)
        return 2
    committed = load(committed_path)
    committed_digest = committed.get("digest")

    # Rebuild from scratch in a subprocess so nothing carries over in memory.
    subprocess.run([sys.executable, os.path.join(root, "scripts", "build_report.py")], check=True)
    rebuilt = load(committed_path)
    rebuilt_digest = rebuilt.get("digest")

    if committed_digest == rebuilt_digest:
        print(f"OK: report recomputed byte-identically. digest={rebuilt_digest}")
        return 0
    print("MISMATCH: recomputed report differs from committed.", file=sys.stderr)
    print(f"  committed: {committed_digest}", file=sys.stderr)
    print(f"  rebuilt:   {rebuilt_digest}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

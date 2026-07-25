"""Select one answer per item, targeting label balance, and record error strata.

Selection is deterministic (fixed seed, sorted iteration) so the judged set
recomputes from the committed generation pool.

ERROR STRATA -- an honesty note that belongs in the code, not only the writeup.
The original brief asked for a semantic taxonomy (arithmetic slip / wrong method /
right answer wrong reasoning / plausible-but-wrong). Assigning those labels
requires reading the reasoning, which requires either hand-annotation or a model
label -- and a model label is exactly what this study refuses to put in its
trusted base. So the semantic taxonomy is **NOT DONE**, and is reported as such.

What is recorded instead is machine-derived and objective:
  * gsm8k wrong answers: relative error |got-gold|/|gold|, split at 10% into
    NEAR_MISS (consistent with an arithmetic slip) and FAR_OFF (consistent with a
    wrong method). This is a proxy for the taxonomy, not the taxonomy.
  * mbpp wrong answers: the actual failure mode from the test runner
    (TIMEOUT / EXCEPTION / ASSERTION), read off execution, not inferred.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from evaltrust.agreement import items as I  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "agreement"
SEED = 20260721


def stratum(item: I.Item, rec: dict) -> str:
    if rec["label"]:
        return "CORRECT"
    if item.domain == "gsm8k":
        m = re.search(r"extracted (-?\d+) vs gold (-?\d+)", rec.get("label_note", ""))
        if m:
            got, gold = int(m.group(1)), int(m.group(2))
            if gold != 0 and abs(got - gold) / abs(gold) <= 0.10:
                return "WRONG_NEAR_MISS"
            return "WRONG_FAR_OFF"
        return "WRONG_UNCLASSIFIED"
    note = rec.get("label_note", "")
    if "TIMEOUT" in note:
        return "WRONG_TIMEOUT"
    if "AssertionError" in note:
        return "WRONG_ASSERTION"
    return "WRONG_EXCEPTION"


def main() -> None:
    items = {d["id"]: I.Item(**d) for d in json.loads((DATA / "items.json").read_text())}
    answers = json.loads((DATA / "answers.json").read_text())

    pool: dict[str, list[dict]] = defaultdict(list)
    for rec in answers.values():
        if rec.get("ok") and rec.get("label") is not None:
            pool[rec["item"]].append(rec)

    rng = random.Random(SEED)
    selected = {}
    n_missing = 0
    for iid in sorted(items):
        cands = sorted(pool.get(iid, []), key=lambda r: r["generator"])
        if not cands:
            n_missing += 1
            continue
        wrong = [c for c in cands if not c["label"]]
        right = [c for c in cands if c["label"]]
        # Take a WRONG answer wherever one exists, otherwise a correct one. The
        # ceiling on wrong-label share is set by how many items any generator got
        # wrong, so this rule attains the maximum balance the pool allows. It
        # skews the generator mix on wrong items toward the weaker generators,
        # which is why the selected generator is recorded per item.
        prefer = wrong if wrong else right
        chosen = rng.choice(prefer) if prefer else rng.choice(cands)
        it = items[iid]
        selected[iid] = {
            "item": iid, "domain": it.domain, "prompt": it.prompt,
            "answer": chosen["text"], "generator": chosen["generator"],
            "truth": bool(chosen["label"]), "label_note": chosen["label_note"],
            "stratum": stratum(it, chosen),
            "n_candidates": len(cands), "n_wrong_available": len(wrong),
        }

    (DATA / "judged_set.json").write_text(json.dumps(selected, indent=1, sort_keys=True))

    n = len(selected)
    n_true = sum(1 for v in selected.values() if v["truth"])
    print(f"judged set: {n} items ({n_missing} items had no usable generation)")
    print(f"  label balance: {n_true} correct / {n - n_true} wrong "
          f"({n_true/max(1,n):.1%} correct)")
    for dom in ("gsm8k", "mbpp"):
        sub = [v for v in selected.values() if v["domain"] == dom]
        t = sum(1 for v in sub if v["truth"])
        print(f"  {dom:6s} n={len(sub):3d}  {t} correct / {len(sub)-t} wrong ({t/max(1,len(sub)):.1%})")
    strata: dict[str, int] = defaultdict(int)
    for v in selected.values():
        strata[v["stratum"]] += 1
    print("  strata:", dict(sorted(strata.items())))


if __name__ == "__main__":
    main()

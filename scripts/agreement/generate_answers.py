"""Generate candidate answers from the generator roster, and label them against
objective ground truth.

Every generator runs on every item, producing a pool from which the judged set is
selected (next script) to hit a label balance. Labels come from the GSM8K integer
key or from executing the candidate against MBPP's test list -- never from a model.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from evaltrust.agreement import items as I          # noqa: E402
from evaltrust.agreement import prompts as P        # noqa: E402
from evaltrust.agreement.providers import Client    # noqa: E402
from evaltrust.agreement.roster import GENERATORS   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "agreement"
CACHE = DATA / "cache" / "gen"


def gen_prompt(item: I.Item) -> str:
    if item.domain == "gsm8k":
        return P.GEN_GSM8K.format(prompt=item.prompt)
    sig = item.gold[0] if item.gold else ""
    return P.GEN_MBPP.format(prompt=item.prompt, signature=sig)


def label(item: I.Item, text: str) -> tuple[bool | None, str]:
    """Objective ground-truth label for a generated answer. None = unusable."""
    if item.domain == "gsm8k":
        got = I.extract_gsm8k_answer(text)
        if got is None:
            return None, "no numeric answer extractable"
        return got == item.gold, f"extracted {got} vs gold {item.gold}"
    code = I.extract_code(text)
    if not code:
        return None, "no code extractable"
    ok, note = I.run_tests(code, item.gold)
    return ok, note


def main() -> None:
    all_items = [I.Item(**d) for d in json.loads((DATA / "items.json").read_text())]
    client = Client(CACHE)
    only = sys.argv[1] if len(sys.argv) > 1 else None
    gens = [g for g in GENERATORS if not only or g.provider == only]
    print(f"{len(all_items)} items x {len(gens)} generators = {len(all_items)*len(gens)} calls")

    out_path = DATA / "answers.json"
    existing = json.loads(out_path.read_text()) if out_path.exists() else {}

    def work(args):
        gen, item = args
        c = client.call(gen.provider, gen.api_model, gen_prompt(item),
                        tag="gen", max_tokens=700, timeout=240)
        return gen, item, c

    jobs = [(g, it) for g in gens for it in all_items]
    workers = 3 if only == "ollama" else 12
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for gen, item, c in ex.map(work, jobs):
            done += 1
            key = f"{item.id}__{gen.name}"
            if not c.ok:
                existing[key] = {"item": item.id, "domain": item.domain,
                                 "generator": gen.name, "ok": False,
                                 "error": c.error, "text": ""}
            else:
                lab, note = label(item, c.text)
                existing[key] = {"item": item.id, "domain": item.domain,
                                 "generator": gen.name, "ok": True,
                                 "text": c.text, "label": lab, "label_note": note,
                                 "params": c.params_sent}
            if done % 200 == 0:
                print(f"  {done}/{len(jobs)}", flush=True)
                out_path.write_text(json.dumps(existing, indent=1, sort_keys=True))

    out_path.write_text(json.dumps(existing, indent=1, sort_keys=True))
    usable = [v for v in existing.values() if v.get("ok") and v.get("label") is not None]
    correct = sum(1 for v in usable if v["label"])
    print(f"\nwrote {len(existing)} generations; {len(usable)} usable; "
          f"{correct} correct ({correct/max(1,len(usable)):.1%})")


if __name__ == "__main__":
    main()

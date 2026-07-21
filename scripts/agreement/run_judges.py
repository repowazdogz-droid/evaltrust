"""Run every judge over the judged set (Experiment 1 + E2's inputs).

Verdict parsing returns **None** when the judge did not commit to a parseable
answer. It is never coerced to a verdict. Pre-registration §6.1 requires this:
defaulting an unparsed verdict to FAIL would make two broken judges agree
perfectly at low accuracy, which is visually identical to the finding E1 hunts.

Usage:
    python scripts/agreement/run_judges.py                  # all judges
    python scripts/agreement/run_judges.py ollama           # one provider
    python scripts/agreement/run_judges.py anthropic openai
"""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from evaltrust.agreement import items as I           # noqa: E402
from evaltrust.agreement import prompts as P         # noqa: E402
from evaltrust.agreement.providers import Client     # noqa: E402
from evaltrust.agreement.roster import JUDGES        # noqa: E402
from evaltrust.agreement.store import load_verdicts, save_judge_verdicts  # noqa: E402
from evaltrust.agreement.verdicts import parse_verdict  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "agreement"
CACHE = DATA / "cache" / "judge"

# Deliberately mis-prompted control judges (pre-registration §8.4). INADMISSIBLE
# as E1-P1 evidence; they exist only to prove the analysis can see a
# high-agreement/low-accuracy pair when one is definitely present.
ADVERSARIAL = (
    ("adv-ctrl-openai", "openai", "gpt-4.1-mini"),
    ("adv-ctrl-google", "google", "gemini-2.5-flash"),
)


def substring_judge(rec: dict, item: I.Item) -> bool:
    """Does the gold answer appear anywhere in the response? (A real, deployed,
    bad scoring method -- included to span the low-accuracy end of the roster.)"""
    if item.domain == "gsm8k":
        return str(item.gold) in rec["answer"].replace(",", "")
    # For code: does the response mention the function name under test?
    names = re.findall(r"assert\s+(\w+)\s*\(", " ".join(item.gold))
    return bool(names) and names[0] in rec["answer"]


def exec_oracle(rec: dict, item: I.Item) -> bool:
    """Deterministic near-oracle: re-derive the label the same way ground truth
    was derived. Its agreement with truth is IN-SAMPLE by construction and is
    reported as such, never as evidence that the oracle is reliable."""
    if item.domain == "gsm8k":
        return I.extract_gsm8k_answer(rec["answer"]) == item.gold
    ok, _ = I.run_tests(I.extract_code(rec["answer"]), item.gold)
    return ok


def _flush(out: dict) -> None:
    """Persist each judge to its own file (see evaltrust.agreement.store)."""
    by_judge: dict[str, dict] = {}
    for k, v in out.items():
        by_judge.setdefault(v["judge"], {})[k] = v
    for judge, recs in by_judge.items():
        save_judge_verdicts(DATA, judge, recs)


def main() -> None:
    # Args are provider names (anthropic/openai/google/ollama/deterministic) or
    # judge names. Local models MUST be run one at a time: interleaving two
    # 8-20GB models forces ollama to evict and reload between calls, which costs
    # far more than inference itself.
    args = set(sys.argv[1:])
    judge_names = {j.name for j in JUDGES} | {a[0] for a in ADVERSARIAL}
    wanted_judges = args & judge_names
    providers = (args - judge_names) or None
    judged = json.loads((DATA / "judged_set.json").read_text())
    items = {d["id"]: I.Item(**d) for d in json.loads((DATA / "items.json").read_text())}
    client = Client(CACHE)

    # Per-judge files: concurrent API and local runs must not clobber each other.
    out: dict = {}

    todo = [j for j in JUDGES
            if (j.name in wanted_judges) or (not wanted_judges and (not providers or j.provider in providers))]

    # Deterministic judges: pure functions, no cache needed.
    for j in todo:
        if j.provider != "deterministic":
            continue
        fn = substring_judge if j.name == "substring" else exec_oracle
        for iid, rec in sorted(judged.items()):
            out[f"{iid}__{j.name}"] = {
                "item": iid, "judge": j.name, "verdict": bool(fn(rec, items[iid])),
                "parsed": True, "ok": True,
            }
        save_judge_verdicts(DATA, j.name, {k: v for k, v in out.items() if v["judge"] == j.name})
        print(f"[det] {j.name}: {len(judged)} verdicts")

    # LLM judges (+ adversarial controls when their provider is in scope).
    llm_jobs = []
    for j in todo:
        if j.provider == "deterministic":
            continue
        for iid, rec in sorted(judged.items()):
            llm_jobs.append((j.name, j.provider, j.api_model, iid, rec, False))
    for name, prov, api in ADVERSARIAL:
        if providers and prov not in providers:
            continue
        for iid, rec in sorted(judged.items()):
            if rec["domain"] == "gsm8k":     # the control rule is gsm8k-specific
                llm_jobs.append((name, prov, api, iid, rec, True))

    if not llm_jobs:
        return

    def work(job):
        name, prov, api, iid, rec, adv = job
        if adv:
            prompt = P.JUDGE_ADVERSARIAL.format(prompt=rec["prompt"], answer=rec["answer"])
        else:
            prompt = P.judge_prompt(rec["domain"], rec["prompt"], rec["answer"])
        c = client.call(prov, api, prompt, tag="judge-v1", max_tokens=900, timeout=300)
        return name, iid, c

    workers = 2 if providers == {"ollama"} else 10
    print(f"{len(llm_jobs)} judge calls, {workers} workers")
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for name, iid, c in ex.map(work, llm_jobs):
            done += 1
            v = parse_verdict(c.text) if c.ok else None
            out[f"{iid}__{name}"] = {
                "item": iid, "judge": name, "verdict": v,
                "parsed": v is not None, "ok": c.ok,
                "error": "" if c.ok else c.error[:200],
                "raw": c.text[:400],
            }
            if done % 400 == 0:
                print(f"  {done}/{len(llm_jobs)}", flush=True)
                _flush(out)

    _flush(out)
    out = load_verdicts(DATA)

    # Report health per judge -- the harness check the pre-registration requires.
    print("\njudge health (unparsed/errors are DROPPED, not defaulted):")
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0, 0])
    for v in out.values():
        a = agg[v["judge"]]
        a[0] += 1
        a[1] += 0 if v["ok"] else 1
        a[2] += 0 if v["parsed"] else 1
    for name in sorted(agg):
        n, err, unp = agg[name]
        flag = "  <-- CHECK" if (err + unp) / max(1, n) > 0.05 else ""
        print(f"  {name:22s} n={n:4d} errors={err:4d} unparsed={unp:4d}{flag}")


if __name__ == "__main__":
    main()

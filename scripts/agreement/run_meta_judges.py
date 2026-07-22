"""Experiment 2: does a meta-judge catch a judge's errors, or inherit them?

The meta-judge sees the item, the answer, and the judge's verdict. It never sees
ground truth. It answers one question: was that verdict correct?

DESIGN -- fully crossed, paired on items.
Every meta-judge grades every focal judge, on the SAME enriched item sample per
focal judge. Full crossing matters: with a partial design, "same-vendor
meta-judges catch less" could simply mean the same-vendor cells happened to
contain weaker meta-judges. Crossing lets meta-judge ability and focal-judge
difficulty be held fixed while family relationship varies.

SAMPLING -- deliberately error-enriched, so rates are reported PER STRATUM.
For each focal judge we take up to 40 of its false passes, up to 40 of its false
fails, and 40 verdicts it got right. A pooled "meta-judge accuracy" over this
sample would be a function of our enrichment ratio rather than of the meta-judge,
so it is never reported (pre-registration §5).
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from evaltrust.agreement import prompts as P        # noqa: E402
from evaltrust.agreement.providers import Client    # noqa: E402
from evaltrust.agreement.roster import BY_NAME      # noqa: E402
from evaltrust.agreement.store import load_verdicts, save_judge_verdicts  # noqa: E402
from evaltrust.agreement.verdicts import parse_verdict  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "agreement"
CACHE = DATA / "cache" / "meta"
SEED = 20260721
CAP_ERR, CAP_OK = 40, 40

# Focal judges: span vendors, and include the open-weight models where lineage
# is actually verifiable rather than merely declared.
FOCAL = ("claude-sonnet-4-6", "gpt-4.1-mini", "gemini-2.5-flash",
         "qwen3-14b", "gemma3-12b", "hermes3-8b")

# Meta-judges: for every focal judge this roster contains itself, a same-vendor
# model of a different size, and several different-vendor models.
META = ("claude-sonnet-4-6", "claude-opus-4-5",
        "gpt-4.1-mini", "gpt-4.1",
        "gemini-2.5-flash", "gemini-2.5-pro",
        "qwen3-14b", "qwen3-32b",
        "gemma3-12b", "hermes3-8b")


def build_samples(judged: dict, verdicts: dict) -> dict[str, list[dict]]:
    """Per focal judge, an enriched, deterministic sample of its verdicts."""
    rng = random.Random(SEED)
    out = {}
    for fj in FOCAL:
        fp, fn, ok = [], [], []
        for iid in sorted(judged):
            v = verdicts.get(f"{iid}__{fj}")
            if not v or not v.get("parsed"):
                continue
            truth = judged[iid]["truth"]
            rec = {"item": iid, "judge": fj, "judge_verdict": bool(v["verdict"]),
                   "truth": truth, "domain": judged[iid]["domain"]}
            if v["verdict"] == truth:
                rec["kind"] = "CORRECT_VERDICT"; ok.append(rec)
            elif v["verdict"] and not truth:
                rec["kind"] = "FALSE_PASS"; fp.append(rec)
            else:
                rec["kind"] = "FALSE_FAIL"; fn.append(rec)
        sample = (rng.sample(fp, min(CAP_ERR, len(fp)))
                  + rng.sample(fn, min(CAP_ERR, len(fn)))
                  + rng.sample(ok, min(CAP_OK, len(ok))))
        out[fj] = sorted(sample, key=lambda r: (r["kind"], r["item"]))
        print(f"  {fj:20s} sample={len(out[fj]):3d}  "
              f"(FP {len(fp)}->{min(CAP_ERR,len(fp))}, FN {len(fn)}->{min(CAP_ERR,len(fn))}, "
              f"OK {len(ok)}->{min(CAP_OK,len(ok))})")
    return out


def _flush_meta(out: dict) -> None:
    by_meta: dict[str, dict] = {}
    for k, v in out.items():
        by_meta.setdefault(v["meta_judge"], {})[k] = v
    for meta, recs in by_meta.items():
        save_judge_verdicts(DATA, meta, recs, kind="meta_verdicts")


def main() -> None:
    args = set(sys.argv[1:])
    judged = json.loads((DATA / "judged_set.json").read_text())
    verdicts = load_verdicts(DATA)
    client = Client(CACHE)

    print("building enriched samples per focal judge:")
    samples = build_samples(judged, verdicts)
    (DATA / "meta_samples.json").write_text(json.dumps(samples, indent=1, sort_keys=True))

    metas = [m for m in META if not args or m in args or BY_NAME[m].provider in args]
    jobs = []
    for mj in metas:
        m = BY_NAME[mj]
        for fj, sample in sorted(samples.items()):
            for rec in sample:
                jobs.append((mj, m.provider, m.api_model, fj, rec))

    out: dict = {}          # per-meta-judge files; see evaltrust.agreement.store
    print(f"\n{len(jobs)} meta-judge calls across {len(metas)} meta-judges")

    def work(job):
        mj, prov, api, fj, rec = job
        prompt = P.meta_prompt(judged[rec["item"]]["prompt"],
                               judged[rec["item"]]["answer"],
                               rec["judge_verdict"])
        c = client.call(prov, api, prompt, tag="meta-v1", max_tokens=900, timeout=300)
        return mj, fj, rec, c

    workers = 2 if all(BY_NAME[m].provider == "ollama" for m in metas) else 10
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for mj, fj, rec, c in ex.map(work, jobs):
            done += 1
            said = parse_verdict(c.text) if c.ok else None
            judge_was_right = rec["judge_verdict"] == rec["truth"]
            out[f"{rec['item']}__{fj}__{mj}"] = {
                "item": rec["item"], "focal_judge": fj, "meta_judge": mj,
                "kind": rec["kind"], "domain": rec["domain"],
                "judge_verdict": rec["judge_verdict"], "truth": rec["truth"],
                "judge_was_right": judge_was_right,
                "meta_said_verdict_correct": said,
                "parsed": said is not None, "ok": c.ok,
                # The meta-judge is RIGHT when it agrees with whether the judge
                # was actually right -- which requires ground truth WE hold and
                # IT never saw.
                "meta_correct": (None if said is None else said == judge_was_right),
                "error": "" if c.ok else c.error[:200],
            }
            if done % 500 == 0:
                print(f"  {done}/{len(jobs)}", flush=True)
                _flush_meta(out)

    _flush_meta(out)
    out = load_verdicts(DATA, kind="meta_verdicts")

    agg = defaultdict(lambda: [0, 0])
    for v in out.values():
        a = agg[v["meta_judge"]]
        a[0] += 1
        a[1] += 0 if v["parsed"] else 1
    print("\nmeta-judge health (unparsed are DROPPED, never defaulted):")
    for name in sorted(agg):
        n, unp = agg[name]
        print(f"  {name:22s} n={n:5d} unparsed={unp:4d}"
              + ("  <-- CHECK" if unp / max(1, n) > 0.05 else ""))


if __name__ == "__main__":
    main()

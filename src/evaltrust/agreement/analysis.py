"""The pre-registered analyses for E1 and E2. Pure and deterministic.

Everything here reads committed verdict files and returns plain data. No model is
called. No number is computed that is not named in the pre-registration.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Sequence

import numpy as np

from .pairs import (JudgeStats, PairStats, judge_level_bootstrap, judge_stats,
                    pair_stats, pearson, permutation_test_groups, spearman)
from .roster import (BY_NAME, CONTROL_NAMES, JUDGES, bona_fide, is_control,
                     same_base, same_vendor)

# Pre-registered constants (§6.1).
KAPPA_HIGH = 0.80
ACC_LOW = 0.75
# Judges prompted in bad faith: instrument controls, INADMISSIBLE as E1-P1
# evidence because they violate the frozen claim's good-faith premise. Sourced
# from the roster's `kind` field rather than hardcoded here, so a new control
# cannot be added without every call site seeing it.
ADVERSARIAL_JUDGES = set(CONTROL_NAMES)

# TAUTOLOGICAL: the execution oracle applies the SAME function that produced the
# ground-truth labels, so its agreement with truth is guaranteed by construction
# and carries zero information about judge reliability. Its observed accuracy of
# 1.000 is an identity, not a measurement. Including it in the pair analyses
# would inject a fake perfect judge into every pair it appears in, so it is
# excluded from them and reported separately with this explanation.
TAUTOLOGICAL_JUDGES = {"exec-oracle"}

# Judges excluded from the pair-level analyses (still reported per-judge).
EXCLUDED_FROM_PAIRS = TAUTOLOGICAL_JUDGES


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def build_matrix(judged: dict, verdicts: dict, judges: Sequence[str],
                 domain: str | None = None) -> tuple[list[str], dict[str, dict[str, bool]], dict[str, bool]]:
    """Return (items, {judge: {item: verdict}}, {item: truth}) over PARSED verdicts."""
    truth = {i: r["truth"] for i, r in judged.items()
             if domain is None or r["domain"] == domain}
    by_judge: dict[str, dict[str, bool]] = defaultdict(dict)
    for v in verdicts.values():
        if v["judge"] in judges and v.get("parsed") and v["item"] in truth:
            by_judge[v["judge"]][v["item"]] = bool(v["verdict"])
    return sorted(truth), by_judge, truth


def per_judge(judged: dict, verdicts: dict, judges: Sequence[str],
              domain: str | None = None) -> dict[str, JudgeStats]:
    items, by_judge, truth = build_matrix(judged, verdicts, judges, domain)
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for v in verdicts.values():
        if v["judge"] in judges and (domain is None or judged.get(v["item"], {}).get("domain") == domain):
            counts[v["judge"]][0] += 0 if v.get("parsed") else 1
            counts[v["judge"]][1] += 0 if v.get("ok", True) else 1
    out = {}
    for j in judges:
        common = [i for i in items if i in by_judge.get(j, {})]
        if len(common) < 20:
            continue
        out[j] = judge_stats(j, [by_judge[j][i] for i in common],
                             [truth[i] for i in common],
                             n_unparsed=counts[j][0], n_error=counts[j][1])
    return out


def all_pairs(judged: dict, verdicts: dict, judges: Sequence[str],
              domain: str | None = None, min_items: int = 50,
              listwise: bool = False) -> list[PairStats]:
    """Per-pair statistics.

    ``listwise=False`` (pairwise-complete): each pair uses the items BOTH of its
    judges scored. Maximises data per pair, but pairs then differ in both n and
    item difficulty — a judge that selectively declined on hard items makes its
    pairs easier than everyone else's, which is a confound *between* pairs.

    ``listwise=True``: every pair is restricted to the items EVERY judge scored.
    Smaller n, but a common item set and therefore a common difficulty, so pairs
    are comparable to one another. Since the E1 analyses compare pairs *against
    each other* (a correlation across pairs, a within- vs across-lineage
    contrast), comparability is the property that matters, and listwise is the
    primary specification.
    """
    judges = [j for j in judges if j not in EXCLUDED_FROM_PAIRS]
    items, by_judge, truth = build_matrix(judged, verdicts, judges, domain)
    present = [j for j in judges if len(by_judge.get(j, {})) >= min_items]

    common_all: list[str] | None = None
    if listwise:
        # The intersection is taken over BONA FIDE judges only. The adversarial
        # controls are deliberately GSM8K-only (their mis-prompt rule is
        # arithmetic-specific), so including them would collapse the common set
        # to GSM8K and silently delete the MBPP domain -- the domain-shift check
        # the design depends on. Control pairs are instead intersected with the
        # common set individually.
        core = [j for j in present if j not in ADVERSARIAL_JUDGES]
        sets = [set(by_judge[j]) for j in core]
        common_all = sorted(set(items).intersection(*sets)) if sets else []
        if len(common_all) < min_items:
            return []

    out = []
    for i, a in enumerate(present):
        for b in present[i + 1:]:
            if common_all is not None:
                common = common_all
                for j in (a, b):
                    if j in ADVERSARIAL_JUDGES:
                        common = [k for k in common if k in by_judge[j]]
            else:
                common = [k for k in items if k in by_judge[a] and k in by_judge[b]]
            if len(common) < min_items:
                continue
            out.append(pair_stats(a, b,
                                  [by_judge[a][k] for k in common],
                                  [by_judge[b][k] for k in common],
                                  [truth[k] for k in common]))
    return out


def listwise_item_set(judged: dict, verdicts: dict, judges: Sequence[str],
                      domain: str | None = None) -> dict[str, Any]:
    """Size and difficulty of the common item set, versus the full set."""
    judges = [j for j in judges
              if j not in EXCLUDED_FROM_PAIRS and j not in ADVERSARIAL_JUDGES]
    items, by_judge, truth = build_matrix(judged, verdicts, judges, domain)
    present = [j for j in judges if len(by_judge.get(j, {})) >= 50]
    sets = [set(by_judge[j]) for j in present]
    common = sorted(set(items).intersection(*sets)) if sets else []

    def mean_difficulty(subset: Sequence[str]) -> float:
        vals = []
        for it in subset:
            others = [m[it] for m in by_judge.values() if it in m]
            if others:
                vals.append(sum(1 for v in others if v != truth[it]) / len(others))
        return float(np.mean(vals)) if vals else float("nan")

    return {"n_all_items": len(items), "n_common": len(common),
            "n_excluded": len(items) - len(common),
            "mean_difficulty_all": mean_difficulty(items),
            "mean_difficulty_common": mean_difficulty(common),
            "mean_difficulty_excluded": mean_difficulty(
                [i for i in items if i not in set(common)]),
            "judges": present}


# --------------------------------------------------------------------------- #
# E1 analyses
# --------------------------------------------------------------------------- #
def completeness_check(verdicts: dict, expected: Iterable[str],
                       min_usable: int = 500) -> dict[str, Any]:
    """Is every expected judge present with enough USABLE verdicts?

    The load-bearing word is *usable*. A count-based check — "did this judge
    produce 600 rows?" — passes a judge that produced 600 rows of API errors,
    which is exactly how three judges in this study reported complete while
    having failed on every single call. So the count here is over rows that are
    BOTH ``ok`` (the call returned) AND ``parsed`` (it yielded a verdict of the
    expected form). Rows that merely exist do not count toward completeness.

    Returns a structure the caller must act on; it is not advisory.
    """
    exp = sorted(set(expected))
    stats: dict[str, dict[str, int]] = {}
    for j in exp:
        rows = [v for v in verdicts.values() if v.get("judge") == j]
        stats[j] = {
            "rows": len(rows),
            "usable": sum(1 for v in rows if v.get("ok", True) and v.get("parsed")),
            "errors": sum(1 for v in rows if not v.get("ok", True)),
            "unparsed": sum(1 for v in rows if not v.get("parsed")),
        }
    missing = [j for j in exp if stats[j]["usable"] < min_usable]
    # A judge that produced rows but no usable verdicts is the dangerous case:
    # it is invisible to a row-count check and looks like a completed run.
    present_but_unusable = [j for j in missing if stats[j]["rows"] >= min_usable]
    return {"expected": exp, "per_judge": stats, "min_usable": min_usable,
            "missing_or_partial": missing,
            "present_but_unusable": present_but_unusable,
            "complete": not missing}


def missingness(judged: dict, verdicts: dict, judges: Iterable[str]) -> dict[str, Any]:
    """Is a judge's dropped set NON-RANDOM — i.e. disproportionately hard items?

    Two drop mechanisms are tracked SEPARATELY because they are different things
    and pooling them is misleading:

    * **API errors** (quota, rate limit, transport). Infrastructure loss. Says
      nothing about the judge's behaviour. It can still be severely non-random —
      a daily quota dying partway through an ordered item list removes a
      contiguous block, which here cost one judge every single MBPP item — but
      that is an *ordering* artifact, not the judge declining.
    * **Non-commits** — the call returned and the judge would not commit to a
      parseable verdict. This IS judge behaviour, and it is the one where
      "declines on hard items" is a meaningful claim.

    Selectivity is assessed on **non-commits only**. Item difficulty is computed
    without the judge in question and without the controls: the fraction of the
    other bona fide judges (that produced a usable verdict on that item) who got
    it wrong.
    """
    truth = {i: r["truth"] for i, r in judged.items()}
    usable: dict[str, dict[str, bool]] = defaultdict(dict)
    rows: dict[str, set[str]] = defaultdict(set)
    err_items: dict[str, set[str]] = defaultdict(set)
    nc_items: dict[str, set[str]] = defaultdict(set)
    for v in verdicts.values():
        j, it = v.get("judge"), v.get("item")
        if it not in truth:
            continue
        rows[j].add(it)
        ok, parsed = v.get("ok", True), v.get("parsed")
        if ok and parsed:
            # Controls must not enter the difficulty denominator: a mis-prompted
            # judge is wrong by construction and would inflate difficulty exactly
            # where its bad rule misfires.
            if not is_control(j):
                usable[j][it] = bool(v["verdict"])
        elif not ok:
            err_items[j].add(it)
        else:
            nc_items[j].add(it)

    def difficulty_fn(exclude: str):
        def difficulty(item: str) -> float | None:
            others = [(k, m[item]) for k, m in usable.items()
                      if k != exclude and item in m]
            if not others:
                return None
            return sum(1 for _k, verdict in others if verdict != truth[item]) / len(others)
        return difficulty

    out: dict[str, Any] = {}
    for j in sorted(set(judges) & set(rows)):
        n_rows = len(rows[j])
        errs, ncs = sorted(err_items[j]), sorted(nc_items[j])
        answered = sorted(rows[j] - set(errs) - set(ncs))
        difficulty = difficulty_fn(j)
        d_nc = [x for x in (difficulty(i) for i in ncs) if x is not None]
        d_keep = [x for x in (difficulty(i) for i in answered) if x is not None]
        d_err = [x for x in (difficulty(i) for i in errs) if x is not None]

        entry: dict[str, Any] = {
            "n_rows": n_rows,
            "n_dropped": len(errs) + len(ncs),
            "drop_rate": (len(errs) + len(ncs)) / n_rows if n_rows else float("nan"),
            "n_api_error": len(errs),
            "api_error_rate": len(errs) / n_rows if n_rows else float("nan"),
            "n_noncommit": len(ncs),
            "noncommit_rate": len(ncs) / n_rows if n_rows else float("nan"),
            "mean_difficulty_noncommit": float(np.mean(d_nc)) if d_nc else float("nan"),
            "mean_difficulty_api_error": float(np.mean(d_err)) if d_err else float("nan"),
            "mean_difficulty_retained": float(np.mean(d_keep)) if d_keep else float("nan"),
        }
        # Selectivity is a claim about BEHAVIOUR, so it is tested on non-commits.
        if d_nc and d_keep:
            obs, p = permutation_test_groups(
                d_nc + d_keep, [True] * len(d_nc) + [False] * len(d_keep), reps=5000)
            entry["difficulty_gap"] = entry["mean_difficulty_noncommit"] - entry["mean_difficulty_retained"]
            entry["p_permutation"] = p
        else:
            entry["difficulty_gap"] = float("nan")
            entry["p_permutation"] = float("nan")

        if is_control(j):
            entry["assessment"] = "control (instrument; not assessed)"
        elif entry["n_api_error"] > 0.10 * n_rows:
            entry["assessment"] = (
                f"INFRASTRUCTURE LOSS: {entry['api_error_rate']:.1%} of calls failed "
                "(API errors, not judge behaviour). Coverage is incomplete; any "
                "selectivity here is an artifact of WHICH calls failed, not of the "
                "judge declining")
        elif entry["n_noncommit"] == 0:
            entry["assessment"] = "no non-commits"
        elif entry["noncommit_rate"] < 0.02:
            entry["assessment"] = (
                f"NEGLIGIBLE ({entry['n_noncommit']}/{n_rows} = "
                f"{entry['noncommit_rate']:.1%} non-commits)")
        elif entry.get("difficulty_gap", 0) > 0.05 and entry.get("p_permutation", 1) < 0.05:
            entry["assessment"] = (
                f"MATERIAL AND SELECTIVE: {entry['noncommit_rate']:.1%} non-commits and "
                "they are significantly harder than answered items -> accuracy is "
                "conditional on willingness to answer and is biased UPWARD")
        else:
            entry["assessment"] = (
                f"MATERIAL ({entry['noncommit_rate']:.1%} non-commits) but no detected "
                "difficulty skew")
        out[j] = entry
    return out


def judge_configs(cache_dir, judges: Iterable[Any], committed=None) -> dict[str, Any]:
    """Recover the inference configuration ACTUALLY used, per judge.

    Prefers the committed ``inference_configs.json`` (part of the published raw
    data) so a clean clone reproduces the column; the per-call cache it was
    derived from is gitignored. Falls back to the cache when the committed file
    is absent (e.g. mid-collection, before it has been regenerated).

    Read back from the call cache rather than restated from intent, because
    several providers overrode what we asked for: `temperature` is rejected
    outright by newer Anthropic models, and gemini-2.5-pro refuses to disable
    thinking. Those are uncontrolled variables in any cross-judge comparison and
    have to be visible in the results table, not buried in a client module.
    """
    from pathlib import Path
    import json as _json

    if committed is not None and Path(committed).exists():
        rec = _json.loads(Path(committed).read_text())
        names = {getattr(m, "name", str(m)) for m in judges}
        return {k: v for k, v in rec.items() if k in names}

    by_model: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for path in Path(cache_dir).glob("*.json"):
        try:
            rec = _json.loads(path.read_text())
        except (OSError, _json.JSONDecodeError):
            continue
        if not rec.get("ok"):
            continue
        model = rec.get("model", "")
        by_model[model][_json.dumps(rec.get("params_sent", {}), sort_keys=True)] += 1

    out: dict[str, Any] = {}
    for m in judges:
        name = getattr(m, "name", str(m))
        api = getattr(m, "api_model", None)
        variants = by_model.get(api, {})
        if not variants:
            out[name] = {"provider": getattr(m, "provider", "?"), "params": None,
                         "summary": "n/a (deterministic or not yet run)"}
            continue
        best = max(variants.items(), key=lambda kv: kv[1])[0]
        params = _json.loads(best)
        bits = []
        t = params.get("temperature", params.get("temperature", None))
        if t is not None:
            bits.append(f"temp={t}")
        if "reasoning_effort" in params:
            bits.append(f"reasoning={params['reasoning_effort']}")
        if "thinking" in params:
            bits.append(f"thinking={params['thinking']}")
        elif "thinkingConfig" in params:
            tb = params["thinkingConfig"].get("thinkingBudget")
            bits.append("thinking=OFF" if tb == 0 else f"thinkingBudget={tb}")
        elif params.get("think") is False:
            bits.append("thinking=OFF")
        elif params.get("think") is True:
            bits.append("thinking=ON")
        elif isinstance(params.get("think"), str):
            bits.append("no thinking mode")
        out[name] = {"provider": getattr(m, "provider", "?"), "params": params,
                     "summary": ", ".join(bits) or "defaults",
                     "n_variants": len(variants)}
    return out


def admissible(p: PairStats) -> bool:
    """Pre-registered E1-P1 admissibility: bad-faith control judges excluded."""
    return p.judge_a not in ADVERSARIAL_JUDGES and p.judge_b not in ADVERSARIAL_JUDGES


def e1_p1(ps: Sequence[PairStats]) -> dict[str, Any]:
    """Counterexample hunt: does high agreement admit low accuracy?"""
    adm = [p for p in ps if admissible(p)]
    high = [p for p in adm if p.kappa >= KAPPA_HIGH]
    witnesses = [p for p in high if p.mean_acc <= ACC_LOW]
    ctrl_high = [p for p in ps if not admissible(p) and p.kappa >= KAPPA_HIGH]
    ctrl_wit = [p for p in ctrl_high if p.mean_acc <= ACC_LOW]
    res: dict[str, Any] = {
        "kappa_threshold": KAPPA_HIGH, "accuracy_threshold": ACC_LOW,
        "n_pairs_admissible": len(adm),
        "n_high_agreement": len(high),
        "n_witnesses": len(witnesses),
        "confirmed": len(witnesses) > 0,
        "min_mean_acc_among_high_agreement": (min((p.mean_acc for p in high), default=float("nan"))),
        "control_n_high_agreement": len(ctrl_high),
        "control_n_witnesses": len(ctrl_wit),
        "control_fired": len(ctrl_wit) > 0,
    }
    if high:
        worst = min(high, key=lambda p: p.mean_acc)
        res["worst_pair"] = {"judges": [worst.judge_a, worst.judge_b],
                             "kappa": worst.kappa, "mean_acc": worst.mean_acc,
                             "acc_a": worst.acc_a, "acc_b": worst.acc_b,
                             "phi": worst.phi, "n": worst.n}
    res["witnesses"] = [{"judges": [p.judge_a, p.judge_b], "kappa": p.kappa,
                         "mean_acc": p.mean_acc, "acc_a": p.acc_a, "acc_b": p.acc_b,
                         "phi": p.phi, "n": p.n} for p in sorted(witnesses, key=lambda p: p.mean_acc)]
    return res


def e1_p2a(ps: Sequence[PairStats], judges: Sequence[str]) -> dict[str, Any]:
    """Mean error correlation, with a judge-level bootstrap CI."""
    adm = [p for p in ps if admissible(p) and p.phi_defined]
    idx = {(p.judge_a, p.judge_b): p.phi for p in adm}

    def stat(js: Sequence[str]) -> float:
        vals = []
        js = list(js)
        for i, a in enumerate(js):
            for b in js[i + 1:]:
                v = idx.get((a, b), idx.get((b, a)))
                if v is not None and v == v:
                    vals.append(v)
        return float(np.mean(vals)) if vals else float("nan")

    point, lo, hi = judge_level_bootstrap(bona_fide(judges), stat)
    phis = [p.phi for p in adm]
    all_defined = [p.phi for p in ps if p.phi_defined]
    mean_phi_incl_controls = float(np.mean(all_defined)) if all_defined else float("nan")
    return {"n_pairs": len(adm), "mean_phi": point,
            "n_pairs_incl_controls": len(all_defined),
            "mean_phi_incl_controls": mean_phi_incl_controls,
            "ci95_judge_level": [lo, hi],
            "median_phi": float(np.median(phis)) if phis else float("nan"),
            "min_phi": float(np.min(phis)) if phis else float("nan"),
            "max_phi": float(np.max(phis)) if phis else float("nan"),
            "frac_positive": float(np.mean([p > 0 for p in phis])) if phis else float("nan"),
            "published_comparison": _published_phi_comparison(point, len(adm))}


# Below this many pairs, comparing our phi to a published phi is not informative:
# two point numbers landing close together happens a meaningful fraction of the
# time by chance, and there is no distribution to compare.
_PHI_COMPARISON_MIN_PAIRS = 50


def _published_phi_comparison(our_mean: float, n_pairs: int) -> dict[str, Any]:
    """How much weight the comparison against arXiv:2605.29800 can carry.

    Deliberately refuses to call a close match 'consistent' on thin data. Two
    numbers being near each other is what you would expect a meaningful fraction
    of the time by chance, and reading that as corroboration is the
    convergence-mistaken-for-correctness failure -- the same one this study is
    about. The comparison is also across substrates (their NLI items with human
    annotation vs our machine-checkable GSM8K/MBPP), so even at full N it is a
    weak consistency check and never a replication of the same quantity.
    """
    base = {"source": "arXiv:2605.29800 (Nine Judges, Two Effective Votes)",
            "reported_mean_pairwise_phi": 0.391,
            "their_substrate": "3 NLI datasets, 100 human annotations per item, 9 judges / 7 families",
            "our_substrate": "GSM8K + MBPP, machine-checkable ground truth",
            "n_pairs_ours": n_pairs}
    if n_pairs < _PHI_COMPARISON_MIN_PAIRS:
        base["status"] = "NOT YET INFORMATIVE"
        base["note"] = (f"only {n_pairs} pair(s) measured. A point estimate this thin "
                        "cannot corroborate or contradict a published mean. Do not read "
                        "proximity as agreement.")
        return base
    base["status"] = "WEAK CONSISTENCY CHECK"
    base["note"] = ("Even at full N this compares two different substrates and two "
                    "different item populations. Proximity is consistency, not "
                    "replication; distance is a substrate difference to explain, not a "
                    "refutation. Compare the DISTRIBUTION of our per-pair phi against "
                    "their reported mean, never point-to-point.")
    return base


def e1_p2b(ps: Sequence[PairStats], coding: str) -> dict[str, Any]:
    """Within- vs across-lineage error correlation. coding = 'base' | 'vendor'."""
    vals, grp, n_unknown = [], [], 0
    for p in ps:
        if not admissible(p) or not p.phi_defined:
            continue
        a, b = BY_NAME.get(p.judge_a), BY_NAME.get(p.judge_b)
        if a is None or b is None:
            continue
        if coding == "base":
            rel = same_base(a, b)
            if rel is None:          # unverifiable for closed models -- EXCLUDED,
                n_unknown += 1       # not silently counted as "different"
                continue
        else:
            rel = same_vendor(a, b)
        vals.append(p.phi)
        grp.append(bool(rel))
    if not vals or all(grp) or not any(grp):
        return {"coding": coding, "n_pairs": len(vals), "usable": False,
                "n_excluded_unverifiable": n_unknown,
                "note": "no contrast available under this coding"}
    obs, p_perm = permutation_test_groups(vals, grp)
    v = np.asarray(vals); g = np.asarray(grp)
    return {"coding": coding, "usable": True, "n_pairs": len(vals),
            "n_within": int(g.sum()), "n_across": int((~g).sum()),
            "n_excluded_unverifiable": n_unknown,
            "mean_phi_within": float(v[g].mean()), "mean_phi_across": float(v[~g].mean()),
            "difference": obs, "p_permutation": p_perm}


def e1_s1(ps: Sequence[PairStats]) -> dict[str, Any]:
    """Secondary: the originally-specified correlation, against its algebraic floor."""
    adm = [p for p in ps if admissible(p)]
    kap = [p.kappa for p in adm]
    acc = [p.mean_acc for p in adm]
    exc = [p.excess for p in adm]
    slack = [p.slack for p in adm]
    return {"n_pairs": len(adm),
            "pearson_kappa_vs_meanacc": pearson(kap, acc),
            "spearman_kappa_vs_meanacc": spearman(kap, acc),
            "pearson_excess_vs_meanacc": pearson(exc, acc),
            "mean_slack_above_floor": float(np.mean(slack)) if slack else float("nan"),
            "frac_pairs_within_0.05_of_floor": float(np.mean([s <= 0.05 for s in slack])) if slack else float("nan"),
            "note": "corr(kappa, mean accuracy) is partly forced: agreement cannot fall "
                    "below 2*mean_acc-1. corr(excess, mean accuracy) removes the forced "
                    "part, since excess = 2*Cov(a,b) is unconstrained by accuracy."}


# --------------------------------------------------------------------------- #
# E2 analyses
# --------------------------------------------------------------------------- #
def relationship(meta: str, focal: str) -> str:
    if meta == focal:
        return "SAME_MODEL"
    a, b = BY_NAME.get(meta), BY_NAME.get(focal)
    if a is None or b is None:
        return "UNKNOWN"
    if same_base(a, b) is True:
        return "SAME_BASE"
    if same_vendor(a, b):
        return "SAME_VENDOR"
    return "DIFF_VENDOR"


# Pre-registration §7: "If a judge produces fewer than 15 errors of a given
# direction, its cell is reported as under-determined rather than as a rate."
E2_MIN_CELL = 15


def e2_cells(meta_verdicts: dict) -> dict[tuple[str, str], dict[str, Any]]:
    """Per (meta_judge, focal_judge): catch rates by stratum.

    Cells backed by fewer than :data:`E2_MIN_CELL` observations are flagged
    ``under_determined`` and are excluded from the contrasts. This is the
    pre-registered rule, applied mechanically rather than by eye, because the
    false-FAIL strata are the small ones here and are exactly where a tempting
    rate would be least supported.
    """
    agg: dict[tuple[str, str], dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for v in meta_verdicts.values():
        if not v.get("parsed") or v.get("meta_correct") is None:
            continue
        agg[(v["meta_judge"], v["focal_judge"])][v["kind"]].append(bool(v["meta_correct"]))
    out = {}
    for key, strata in agg.items():
        cell: dict[str, Any] = {"meta_judge": key[0], "focal_judge": key[1],
                                "relationship": relationship(key[0], key[1])}
        for kind, label in (("FALSE_PASS", "catch_false_pass"),
                            ("FALSE_FAIL", "catch_false_fail"),
                            ("CORRECT_VERDICT", "correct_on_good_verdict")):
            vals = strata.get(kind, [])
            cell[label] = float(np.mean(vals)) if vals else float("nan")
            cell[f"n_{label}"] = len(vals)
        errs = strata.get("FALSE_PASS", []) + strata.get("FALSE_FAIL", [])
        cell["catch_any_error"] = float(np.mean(errs)) if errs else float("nan")
        cell["n_catch_any_error"] = len(errs)
        # Pre-registered under-determination flags, per metric.
        cell["under_determined"] = sorted(
            m for m, nk in (("catch_false_pass", "n_catch_false_pass"),
                            ("catch_false_fail", "n_catch_false_fail"),
                            ("correct_on_good_verdict", "n_correct_on_good_verdict"),
                            ("catch_any_error", "n_catch_any_error"))
            if cell.get(nk, 0) < E2_MIN_CELL)
        # false-alarm rate: flagged a verdict that was actually right
        good = strata.get("CORRECT_VERDICT", [])
        cell["false_alarm_rate"] = float(1 - np.mean(good)) if good else float("nan")
        out[key] = cell
    return out


_COUNT_KEY = {
    "catch_any_error": "n_catch_any_error",
    "false_alarm_rate": "n_correct_on_good_verdict",
    "correct_on_good_verdict": "n_correct_on_good_verdict",
    "catch_false_pass": "n_catch_false_pass",
    "catch_false_fail": "n_catch_false_fail",
}


def e2_within_meta_contrast(cells: dict, metric: str, min_n: int = E2_MIN_CELL) -> dict[str, Any]:
    """The primary E2 contrast, paired WITHIN each meta-judge.

    Holding the meta-judge fixed removes meta-judge ability from the comparison:
    each meta-judge contributes (its rate on same-vendor-or-closer focal judges)
    minus (its rate on different-vendor focal judges). Only meta-judges that face
    both kinds contribute.
    """
    by_meta: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    # The count key is not always "n_" + metric: false_alarm_rate is derived from
    # the CORRECT_VERDICT stratum, so it is backed by that stratum's count.
    n_key = _COUNT_KEY.get(metric, "n_" + metric)
    for (mj, _fj), c in cells.items():
        val = c.get(metric)
        if val is None or val != val or c.get(n_key, 0) < min_n:
            continue
        related = c["relationship"] in ("SAME_MODEL", "SAME_BASE", "SAME_VENDOR")
        by_meta[mj]["related" if related else "unrelated"].append(val)

    n_excluded_cells = sum(
        1 for c in cells.values()
        if metric in c.get("under_determined", []))
    diffs, detail = [], []
    for mj, d in sorted(by_meta.items()):
        if not d.get("related") or not d.get("unrelated"):
            continue
        r, u = float(np.mean(d["related"])), float(np.mean(d["unrelated"]))
        diffs.append(r - u)
        detail.append({"meta_judge": mj, "related_rate": r, "unrelated_rate": u,
                       "difference": r - u,
                       "n_related_cells": len(d["related"]),
                       "n_unrelated_cells": len(d["unrelated"])})
    if not diffs:
        return {"metric": metric, "usable": False,
                "n_cells_under_determined": n_excluded_cells,
                "note": "no meta-judge faced both related and unrelated focal judges "
                        "with enough observations"}
    arr = np.asarray(diffs)
    rng = np.random.default_rng(20260721)
    boot = np.array([rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(10000)])
    # sign-flip permutation: under H0 the paired difference is symmetric about 0
    perm = np.array([(arr * rng.choice([-1, 1], size=len(arr))).mean() for _ in range(10000)])
    p = float((np.abs(perm) >= abs(arr.mean()) - 1e-12).mean())
    return {"metric": metric, "usable": True, "n_meta_judges": len(diffs),
            "n_cells_under_determined": n_excluded_cells,
            "min_cell_n": E2_MIN_CELL,
            "mean_difference_related_minus_unrelated": float(arr.mean()),
            "ci95_bootstrap_over_meta_judges": [float(np.percentile(boot, 2.5)),
                                                float(np.percentile(boot, 97.5))],
            "p_signflip": p, "per_meta_judge": detail,
            "interpretation": {
                "negative": "related meta-judges catch FEWER errors -> supports "
                            "CROSS-FAMILY-BETTER (arXiv:2512.02304) and the author's "
                            "pre-registered prediction",
                "positive": "related meta-judges catch MORE errors -> supports "
                            "IN-LINEAGE-BETTER (arXiv:2607.06596)"}}


def e2_by_relationship(cells: dict, metric: str, min_n: int = E2_MIN_CELL) -> dict[str, Any]:
    """Unpaired summary by relationship level. Confounded by meta-judge ability;
    reported for transparency alongside the paired contrast, never instead of it."""
    # The count key is not always "n_" + metric: false_alarm_rate is derived from
    # the CORRECT_VERDICT stratum, so it is backed by that stratum's count.
    n_key = _COUNT_KEY.get(metric, "n_" + metric)
    g: dict[str, list[float]] = defaultdict(list)
    for c in cells.values():
        v = c.get(metric)
        if v is None or v != v or c.get(n_key, 0) < min_n:
            continue
        g[c["relationship"]].append(v)
    return {rel: {"n_cells": len(v), "mean": float(np.mean(v)),
                  "sd": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")}
            for rel, v in sorted(g.items())}


def e2_endorsement_mechanism(meta_verdicts: dict, seed: int = 20260721) -> dict[str, Any]:
    """EXPLORATORY (not pre-registered): agreeableness vs failure-to-detect.

    E2's pre-registered contrast shows related meta-judges catching fewer judge
    errors. That is consistent with two different mechanisms, and they carry very
    different implications for oversight design:

    * **Failure to detect** — the meta-judge tries to evaluate and is worse at it
      when the judge is related.
    * **Uniform agreeableness** — the meta-judge simply endorses a related
      judge's verdict more often, whether or not the verdict was right.

    The discriminating quantity is the ENDORSEMENT RATE: how often the meta-judge
    says "that verdict was correct", *ignoring ground truth entirely*. Under
    failure-to-detect, endorsement should rise only where the judge erred. Under
    agreeableness, it rises everywhere.

    NOTE ON WHAT THIS ACTUALLY RESOLVED: on this data, nothing. Endorsement on
    correct verdicts sits near ceiling (0.82-0.95), so the two mechanisms make
    nearly the same raw prediction and a headroom-normalised comparison comes
    back at p = 0.645 with an unstable estimator. The function is retained
    because the failed discrimination is itself worth reporting.

    Reported as exploratory: no hypothesis about endorsement rate was
    pre-registered.
    """
    agg: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for v in meta_verdicts.values():
        if not v.get("parsed") or v.get("meta_said_verdict_correct") is None:
            continue
        rel = relationship(v["meta_judge"], v["focal_judge"])
        key = "related" if rel in ("SAME_MODEL", "SAME_BASE", "SAME_VENDOR") else "unrelated"
        agg[v["meta_judge"]][key].append(bool(v["meta_said_verdict_correct"]))
        # split by whether the judge was actually right, to separate the channels
        sub = "on_judge_error" if not v["judge_was_right"] else "on_judge_correct"
        agg[v["meta_judge"]][f"{key}:{sub}"].append(bool(v["meta_said_verdict_correct"]))

    def contrast(suffix: str = "") -> dict[str, Any]:
        diffs, detail = [], []
        for m in sorted(agg):
            a = agg[m].get(f"related{suffix}")
            b = agg[m].get(f"unrelated{suffix}")
            if not a or not b:
                continue
            r, u = float(np.mean(a)), float(np.mean(b))
            diffs.append(r - u)
            detail.append({"meta_judge": m, "related": r, "unrelated": u,
                           "difference": r - u, "n_related": len(a), "n_unrelated": len(b)})
        if not diffs:
            return {"usable": False}
        arr = np.asarray(diffs)
        rng = np.random.default_rng(seed)
        boot = np.array([rng.choice(arr, size=len(arr), replace=True).mean()
                         for _ in range(10000)])
        perm = np.array([(arr * rng.choice([-1, 1], size=len(arr))).mean()
                         for _ in range(10000)])
        return {"usable": True, "n_meta_judges": len(arr),
                "mean_difference": float(arr.mean()),
                "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "p_signflip": float((np.abs(perm) >= abs(arr.mean()) - 1e-12).mean()),
                "per_meta_judge": detail}

    # Headroom normalisation: endorsement on correct verdicts sits near ceiling,
    # so a raw lift there is not comparable to a raw lift on errors. Express each
    # meta-judge's related-vs-unrelated lift as a fraction of the room available
    # (1 - unrelated baseline), then contrast the two fractions. If this comes
    # back significant, the effect is selective (bigger where the judge erred);
    # if not, uniform agreeableness and selective failure are indistinguishable.
    def headroom():
        fe, fo = [], []
        for m in sorted(agg):
            def frac(sub):
                a = agg[m].get(f"related:{sub}"); b = agg[m].get(f"unrelated:{sub}")
                if not a or not b:
                    return None
                base = float(np.mean(b))
                return (float(np.mean(a)) - base) / (1 - base) if base < 1 else None
            ce, co = frac("on_judge_error"), frac("on_judge_correct")
            if ce is not None:
                fe.append(ce)
            if co is not None:
                fo.append(co)
        # paired difference over meta-judges that have both fractions
        pairs = []
        for m in sorted(agg):
            def frac(sub):
                a = agg[m].get(f"related:{sub}"); b = agg[m].get(f"unrelated:{sub}")
                if not a or not b:
                    return None
                base = float(np.mean(b))
                return (float(np.mean(a)) - base) / (1 - base) if base < 1 else None
            ce, co = frac("on_judge_error"), frac("on_judge_correct")
            if ce is not None and co is not None:
                pairs.append(ce - co)
        if not pairs:
            return {"usable": False}
        arr = np.asarray(pairs)
        rng = np.random.default_rng(seed)
        boot = np.array([rng.choice(arr, size=len(arr), replace=True).mean()
                         for _ in range(10000)])
        perm = np.array([(arr * rng.choice([-1, 1], size=len(arr))).mean()
                         for _ in range(10000)])
        return {"usable": True,
                "mean_headroom_frac_on_error": float(np.mean(fe)) if fe else float("nan"),
                "mean_headroom_frac_on_correct": float(np.mean(fo)) if fo else float("nan"),
                "paired_difference": float(arr.mean()),
                "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "p_signflip": float((np.abs(perm) >= abs(arr.mean()) - 1e-12).mean()),
                "n_meta_judges": len(arr)}

    return {"overall": contrast(),
            "on_judge_error": contrast(":on_judge_error"),
            "on_judge_correct": contrast(":on_judge_correct"),
            "headroom_normalised": headroom()}

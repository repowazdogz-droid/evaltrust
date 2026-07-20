"""Axis 1 — Judge reliability.

For a set of trajectories with human-gold pass/fail labels, measure how well each
judge agrees with gold, and *where it systematically fails*. The output is a
per-judge reliability profile (overall agreement + a per-stress-category error
breakdown), never a single accuracy scalar — because "80% accurate" hides that a
substring judge is ~100% right on exact matches and ~0% right on paraphrase.

Gold labels are the ground-truth oracle here. They are single-annotator on a
small N; that makes them the *trusted base* of this axis, and the profile says so
via an explicit :class:`~evaltrust.types.Claim` of epistemic status.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..stats import Confusion, bootstrap_ci_kappa, cohen_kappa, confusion, raw_agreement
from ..types import Claim, Epistemic, GoldLabel, JudgeVerdict, StressCategory


@dataclass(frozen=True)
class CategoryProfile:
    category: str
    n: int
    gold_pass: int
    judge_pass: int
    disagreements: int
    false_pass: int   # gold fail, judge pass (leniency)
    false_fail: int   # gold pass, judge fail (strictness)

    def to_json(self) -> dict[str, object]:
        return {
            "category": self.category,
            "n": self.n,
            "gold_pass": self.gold_pass,
            "judge_pass": self.judge_pass,
            "disagreements": self.disagreements,
            "disagreement_rate": (self.disagreements / self.n) if self.n else float("nan"),
            "false_pass": self.false_pass,
            "false_fail": self.false_fail,
        }


@dataclass(frozen=True)
class JudgeProfile:
    judge_name: str
    n: int
    provenance: str
    raw_agreement: float
    kappa: float
    kappa_defined: bool
    kappa_ci_low: float
    kappa_ci_high: float
    confusion: Confusion
    by_category: list[CategoryProfile]
    dominant_failure_mode: str
    zero_disagreements: bool  # perfect agreement -> CI is degenerate, evidence is weak

    def to_json(self) -> dict[str, object]:
        return {
            "judge_name": self.judge_name,
            "n": self.n,
            "provenance": self.provenance,
            "raw_agreement": self.raw_agreement,
            "kappa": self.kappa,
            "kappa_defined": self.kappa_defined,
            "kappa_ci_low": self.kappa_ci_low,
            "kappa_ci_high": self.kappa_ci_high,
            "confusion": self.confusion.to_json(),
            "by_category": [c.to_json() for c in self.by_category],
            "dominant_failure_mode": self.dominant_failure_mode,
            "zero_disagreements": self.zero_disagreements,
        }


def _dominant_failure_mode(cats: list[CategoryProfile]) -> str:
    worst = None
    worst_rate = -1.0
    for c in cats:
        if c.n == 0:
            continue
        rate = c.disagreements / c.n
        if rate > worst_rate:
            worst_rate, worst = rate, c
    if worst is None or worst.disagreements == 0:
        return "none (agrees with gold everywhere observed)"
    direction = "too lenient (false PASS)" if worst.false_pass >= worst.false_fail else "too strict (false FAIL)"
    return f"{worst.category}: {worst.disagreements}/{worst.n} disagree, {direction}"


def profile_judge(
    judge_name: str,
    gold: dict[str, GoldLabel],
    verdicts: dict[str, JudgeVerdict],
    kappa_ci_reps: int = 5000,
) -> JudgeProfile:
    """Build one judge's reliability profile over the gold-labelled trajectories."""
    tids = sorted(t for t in gold if t in verdicts)
    g = [gold[t].passed for t in tids]
    p = [verdicts[t].passed for t in tids]
    conf = confusion(g, p)
    kap = cohen_kappa(g, p)
    ci_lo, ci_hi = bootstrap_ci_kappa(g, p, reps=kappa_ci_reps)

    # Per-category breakdown.
    by_cat: list[CategoryProfile] = []
    buckets: dict[StressCategory, list[str]] = defaultdict(list)
    for t in tids:
        buckets[gold[t].stress_category].append(t)
    for cat in StressCategory:
        ts = buckets.get(cat, [])
        if not ts:
            continue
        cg = [gold[t].passed for t in ts]
        cp = [verdicts[t].passed for t in ts]
        cc = confusion(cg, cp)
        by_cat.append(
            CategoryProfile(
                category=cat.value,
                n=len(ts),
                gold_pass=sum(cg),
                judge_pass=sum(cp),
                disagreements=cc.fp + cc.fn,
                false_pass=cc.fp,
                false_fail=cc.fn,
            )
        )

    provenance = verdicts[tids[0]].provenance.value if tids else "unknown"
    return JudgeProfile(
        judge_name=judge_name,
        n=len(tids),
        provenance=provenance,
        raw_agreement=raw_agreement(g, p),
        kappa=kap.value,
        kappa_defined=kap.defined,
        kappa_ci_low=ci_lo,
        kappa_ci_high=ci_hi,
        confusion=conf,
        by_category=by_cat,
        dominant_failure_mode=_dominant_failure_mode(by_cat),
        zero_disagreements=(conf.fp + conf.fn == 0),
    )


def reliability_claims(
    profiles: list[JudgeProfile],
    gold_annotators: set[str],
    gold_provenance: str = "human",
) -> list[Claim]:
    """Turn profiles into epistemically-tagged claims for the report.

    ``gold_provenance`` is stated verbatim so the ground-truth source is never
    mislabelled (e.g. assistant-adjudicated real labels must not read as human)."""
    claims: list[Claim] = []
    claims.append(
        Claim(
            text=(
                "Gold labels are the trusted base of this axis: single-annotator "
                f"({sorted(gold_annotators)}), small N. Judge agreement is measured "
                "against them, so any labelling error propagates into every number below."
            ),
            status=Epistemic.OBSERVATION,
            evidence=f"gold label provenance = {gold_provenance}, single annotator",
        )
    )
    for pr in profiles:
        if not pr.kappa_defined:
            claims.append(
                Claim(
                    text=f"Judge '{pr.judge_name}' kappa is undefined (a rater is constant on this set).",
                    status=Epistemic.OBSERVATION,
                    evidence=f"confusion={pr.confusion.to_json()}",
                )
            )
            continue
        claims.append(
            Claim(
                text=(
                    f"Judge '{pr.judge_name}': kappa={pr.kappa:.3f} "
                    f"[{pr.kappa_ci_low:.3f}, {pr.kappa_ci_high:.3f}], "
                    f"raw agreement={pr.raw_agreement:.3f}. Dominant failure: {pr.dominant_failure_mode}."
                ),
                status=Epistemic.OBSERVATION,
                evidence=f"n={pr.n}, provenance={pr.provenance}",
            )
        )
        if pr.zero_disagreements:
            # A perfect kappa with a [1,1] CI is the least informative result, not
            # the most: every bootstrap resample of a zero-disagreement set agrees,
            # so the CI is degenerate. This is "no counterexample at N", an upper
            # bound on evidence, NOT proof the judge is reliable.
            claims.append(
                Claim(
                    text=(
                        f"Judge '{pr.judge_name}' has ZERO disagreements with gold on n={pr.n}. "
                        "The kappa CI is degenerate ([1,1] by construction); read this as 'no "
                        "counterexample found at this N', not as proven reliability. At larger scale "
                        "AgentProp-Bench (arXiv 2604.16706) found even ensemble judges imperfect "
                        "(kappa=0.432)."
                    ),
                    status=Epistemic.INFERENCE,
                    evidence="fp+fn==0; bootstrap CI cannot express uncertainty on a perfect set",
                )
            )
    return claims

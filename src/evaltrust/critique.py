"""Methodology-critique mode.

Take a *published* agent-benchmark result — described by how it was scored, how
many times each task was run, and whether its judge and attribution were
validated — and re-analyze it under EvalTrust's three axes, flagging where the
original methodology is fragile:

* judge unvalidated  -> its headline score may not track ground truth (axis 1),
* variance hidden    -> a single-run number can flip on re-run (axis 3),
* attribution guessed -> failure causes asserted beyond what a trace supports (axis 2).

Two levels of critique:

* :func:`critique_methodology` reasons about a benchmark's *description*. Its
  claims are INFERENCE (we are reasoning about their process), except where the
  description states a fact (OBSERVATION).
* If the benchmark's raw per-trial data is available, the axes modules recompute
  the honest numbers directly — that is OBSERVATION over their data and is the
  stronger demonstration.

Nothing here fabricates a benchmark's internals: unknown fields are reported as
UNKNOWN, never assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import Claim, Epistemic


@dataclass(frozen=True)
class BenchmarkMethodology:
    """A structured description of how a published benchmark scored agents.

    Use ``None`` for anything the paper does not state — the critique will report
    it as UNKNOWN rather than assume a value."""

    name: str
    scoring_method: str            # "substring" | "single_llm" | "ensemble" | "human" | "unknown"
    judge_validated_against_human: bool | None
    human_agreement_kappa: float | None
    n_trials_per_task: int | None  # 1 means single-run
    reports_variance: bool | None
    reports_attribution: bool | None
    attribution_validated: bool | None
    source: str = ""

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "scoring_method": self.scoring_method,
            "judge_validated_against_human": self.judge_validated_against_human,
            "human_agreement_kappa": self.human_agreement_kappa,
            "n_trials_per_task": self.n_trials_per_task,
            "reports_variance": self.reports_variance,
            "reports_attribution": self.reports_attribution,
            "attribution_validated": self.attribution_validated,
            "source": self.source,
        }


# Citations verified against primary sources (see writeup/REFERENCES.md).
_CITE_JUDGE = "AgentProp-Bench (arXiv 2604.16706): substring scoring agrees with humans at kappa=0.049."
_CITE_VARIANCE = "tau-bench (arXiv 2406.12045) & non-determinism study (arXiv 2407.10457): single-run scores are unstable; use pass^k."
_CITE_ATTRIB = "Who&When (arXiv 2505.00212): best automated method pinpoints the failing step ~14% of the time."


def critique_methodology(m: BenchmarkMethodology) -> list[Claim]:
    claims: list[Claim] = []

    # --- Axis 1: judge reliability ---------------------------------------- #
    if m.scoring_method in ("substring", "exact_match"):
        claims.append(Claim(
            text=(f"[{m.name}] Axis-1 fragility: scores via {m.scoring_method}, a heuristic judge. "
                  "Heuristic scoring is known to miss paraphrase and be fooled by verbosity."),
            status=Epistemic.INFERENCE,
            evidence=_CITE_JUDGE,
        ))
    if m.judge_validated_against_human is False:
        claims.append(Claim(
            text=f"[{m.name}] Axis-1 fragility: the judge was NOT validated against human labels; "
                 "its agreement with ground truth is unknown.",
            status=Epistemic.OBSERVATION,
            evidence="methodology states judge_validated_against_human = False",
        ))
    elif m.judge_validated_against_human is None:
        claims.append(Claim(
            text=f"[{m.name}] Axis-1 unknown: the write-up does not state whether the judge was validated "
                 "against humans. Its reliability cannot be assessed from the description.",
            status=Epistemic.UNKNOWN,
            evidence="judge_validated_against_human not reported",
        ))
    elif m.judge_validated_against_human is True and m.human_agreement_kappa is not None:
        strength = ("only slight/none" if m.human_agreement_kappa < 0.2 else
                    "fair" if m.human_agreement_kappa < 0.4 else
                    "moderate" if m.human_agreement_kappa < 0.6 else "substantial")
        claims.append(Claim(
            text=f"[{m.name}] Axis-1: judge validated at kappa={m.human_agreement_kappa:.3f} "
                 f"({strength} agreement).",
            status=Epistemic.OBSERVATION,
            evidence="methodology reports a human-agreement kappa",
        ))

    # --- Axis 3: variance -------------------------------------------------- #
    if m.n_trials_per_task == 1:
        claims.append(Claim(
            text=f"[{m.name}] Axis-3 fragility: each task run once (single-run scoring). Run-to-run "
                 "variance is unmeasured, so a reported difference may not survive repeated trials.",
            status=Epistemic.OBSERVATION,
            evidence=f"n_trials_per_task=1; {_CITE_VARIANCE}",
        ))
    elif m.n_trials_per_task is None:
        claims.append(Claim(
            text=f"[{m.name}] Axis-3 unknown: the number of trials per task is not stated; "
                 "whether scores are variance-honest cannot be determined.",
            status=Epistemic.UNKNOWN,
            evidence="n_trials_per_task not reported",
        ))
    if m.reports_variance is False:
        claims.append(Claim(
            text=f"[{m.name}] Axis-3 fragility: no variance / confidence interval reported alongside scores.",
            status=Epistemic.OBSERVATION,
            evidence="methodology states reports_variance = False",
        ))

    # --- Axis 2: attribution ---------------------------------------------- #
    if m.reports_attribution and not m.attribution_validated:
        claims.append(Claim(
            text=f"[{m.name}] Axis-2 fragility: failure causes are reported but not validated as "
                 "trace-supported; some attributions may be inferred or unknowable.",
            status=Epistemic.INFERENCE,
            evidence=_CITE_ATTRIB,
        ))

    if not claims:
        claims.append(Claim(
            text=f"[{m.name}] No axis-level fragility detected from the description "
                 "(this reflects the description, not an independent audit of the benchmark).",
            status=Epistemic.INFERENCE,
            evidence="all described fields pass the axis checks",
        ))
    return claims

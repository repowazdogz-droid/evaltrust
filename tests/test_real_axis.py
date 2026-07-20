"""Tests for the REAL-corpus plumbing, using synthetic fixtures (no live models).

These guard the honesty properties of the real path: assistant provenance is
never rendered as human; the numeric oracle's own error is surfaced; the zero-
disagreement refusal still applies on real-shaped data.
"""

from __future__ import annotations

from evaltrust.report import assemble, build_real_judge_axis, render_markdown
from evaltrust.types import GoldLabel, JudgeVerdict, Provenance, StressCategory


def _gold(passes: dict[str, bool]) -> dict[str, GoldLabel]:
    return {
        tid: GoldLabel(tid, p, StressCategory.NATURAL, "assistant-adjudicator@claude",
                       Provenance.ASSISTANT)
        for tid, p in passes.items()
    }


def _verdicts(name: str, prov: Provenance, passes: dict[str, bool]) -> dict[str, JudgeVerdict]:
    return {tid: JudgeVerdict(name, tid, p, prov) for tid, p in passes.items()}


def test_real_axis_discloses_assistant_provenance_and_not_done():
    gold = _gold({"a": True, "b": False, "c": True, "d": False})
    verdicts = {
        "numeric_oracle": _verdicts("numeric_oracle", Provenance.DETERMINISTIC,
                                    {"a": True, "b": False, "c": True, "d": True}),  # 1 wrong
        "substring": _verdicts("substring", Provenance.DETERMINISTIC,
                               {"a": True, "b": True, "c": True, "d": True}),  # lenient
    }
    section = build_real_judge_axis(gold, verdicts, kappa_ci_reps=500)
    text = " ".join(c["text"] for c in section["claims"]).lower()
    assert "assistant-adjudicated" in text
    assert "not done" in text
    assert "objective gsm8k integer" in text
    # numeric oracle's own error is surfaced, not hidden
    assert "numeric oracle" in text and "disagrees" in text


def test_assistant_provenance_never_rendered_as_human():
    gold = _gold({"a": True, "b": False})
    verdicts = {"numeric_oracle": _verdicts("numeric_oracle", Provenance.DETERMINISTIC,
                                            {"a": True, "b": False})}
    section = build_real_judge_axis(gold, verdicts, kappa_ci_reps=200)
    report = assemble({"judge_reliability_real": section}, meta={"tool": "evaltrust"})
    md = render_markdown(report).lower()
    assert "assistant-adjudicated" in md
    # The word "human" may appear only in a NOT-DONE / negative sense, never as the label source.
    assert "human-adjudicated" not in md and "human gold" not in md


def test_real_axis_zero_disagreement_refusal_applies():
    # A judge matching adjudication perfectly on small N must trigger the same
    # "no counterexample at N" refusal as the controlled axis.
    gold = _gold({"a": True, "b": False, "c": True})
    verdicts = {"llm:x": _verdicts("llm:x", Provenance.LLM_CACHED,
                                   {"a": True, "b": False, "c": True})}
    section = build_real_judge_axis(gold, verdicts, kappa_ci_reps=300)
    text = " ".join(c["text"] for c in section["claims"]).lower()
    assert "no counterexample" in text

from __future__ import annotations

from evaltrust.critique import BenchmarkMethodology, critique_methodology
from evaltrust.types import Epistemic


def _statuses(claims):
    return {c.status for c in claims}


def _text(claims):
    return " ".join(c.text.lower() for c in claims)


def test_fragile_benchmark_is_flagged_on_all_three_axes():
    m = BenchmarkMethodology(
        name="Fragile", scoring_method="substring",
        judge_validated_against_human=False, human_agreement_kappa=None,
        n_trials_per_task=1, reports_variance=False,
        reports_attribution=True, attribution_validated=False,
    )
    claims = critique_methodology(m)
    txt = _text(claims)
    assert "axis-1" in txt and "axis-3" in txt and "axis-2" in txt


def test_unknown_fields_are_reported_as_unknown_not_assumed():
    m = BenchmarkMethodology(
        name="Sparse", scoring_method="unknown",
        judge_validated_against_human=None, human_agreement_kappa=None,
        n_trials_per_task=None, reports_variance=None,
        reports_attribution=None, attribution_validated=None,
    )
    claims = critique_methodology(m)
    assert Epistemic.UNKNOWN in _statuses(claims)


def test_clean_benchmark_not_over_flagged():
    m = BenchmarkMethodology(
        name="Clean", scoring_method="ensemble",
        judge_validated_against_human=True, human_agreement_kappa=0.72,
        n_trials_per_task=10, reports_variance=True,
        reports_attribution=False, attribution_validated=None,
    )
    claims = critique_methodology(m)
    txt = _text(claims)
    assert "fragility" not in txt  # no fragility findings for a clean methodology

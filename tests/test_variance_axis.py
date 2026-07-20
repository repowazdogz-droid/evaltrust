from __future__ import annotations

from evaltrust.axes.variance import analyze, collect_outcomes
from evaltrust.types import Step, StepKind, Trajectory


def _mk(model, task, trial, passed):
    a = "CORRECT" if passed else "WRONG"
    return Trajectory(id=f"{task}__{model}__{trial}", task_id=task, model=model, trial=trial,
                      final_answer=a, steps=(Step(0, StepKind.FINAL, a),))


def _scorer(t: Trajectory) -> bool:
    return t.final_answer == "CORRECT"


def test_collect_outcomes_orders_by_trial():
    trajs = [_mk("a", "t1", 2, True), _mk("a", "t1", 0, False), _mk("a", "t1", 1, True)]
    out = collect_outcomes(trajs, _scorer)
    assert out["a"]["t1"] == [False, True, True]  # trial order 0,1,2


def test_identical_models_not_distinguishable():
    trajs = []
    pattern = [True, False, True, False, True, False]
    for task in ("t1", "t2", "t3"):
        for model in ("a", "b"):
            for i, p in enumerate(pattern):
                trajs.append(_mk(model, task, i, p))
    out = collect_outcomes(trajs, _scorer)
    rep = analyze(out, reps=2000)
    assert rep.models == ["a", "b"]
    assert len(rep.comparisons) == 1
    assert not rep.comparisons[0].distinguishable
    # flags the cells where a single run could report either outcome
    assert rep.single_run_unreliable_cells


def test_clear_difference_is_distinguishable():
    # 8 tasks needed to clear the permutation-test granularity floor (2/2**n_tasks).
    trajs = []
    for t in range(8):
        for i in range(6):
            trajs.append(_mk("a", f"t{t}", i, True))
            trajs.append(_mk("b", f"t{t}", i, False))
    out = collect_outcomes(trajs, _scorer)
    rep = analyze(out, reps=2000)
    assert rep.comparisons[0].distinguishable


def test_report_counts_indistinguishable_pairs():
    trajs = []
    pattern = [True, False, True, False]
    for task in ("t1", "t2"):
        for model in ("a", "b"):
            for i, p in enumerate(pattern):
                trajs.append(_mk(model, task, i, p))
    out = collect_outcomes(trajs, _scorer)
    rep = analyze(out, reps=1500).to_json()
    assert rep["n_indistinguishable_pairs"] == 1

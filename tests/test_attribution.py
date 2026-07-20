from __future__ import annotations

from evaltrust.axes.attribution import attribute, summarize
from evaltrust.types import EvidenceClass, FailureLocus, Step, StepKind, Trajectory


def _traj(tid, steps, answer="x"):
    return Trajectory(id=tid, task_id="a", model="m", trial=0, final_answer=answer, steps=tuple(steps))


def test_argument_error_is_observed():
    t = _traj("a1", [
        Step(1, StepKind.TOOL_CALL, "call", tool_name="w"),
        Step(2, StepKind.TOOL_RESULT, "e", tool_name="w", tool_ok=False,
             tool_error="invalid argument: bad date"),
    ])
    a = attribute(t, failed=True)
    assert a.locus == FailureLocus.ARGUMENT
    assert a.evidence == EvidenceClass.OBSERVED


def test_tool_error_unrecovered_is_observed():
    t = _traj("a2", [
        Step(1, StepKind.TOOL_CALL, "call", tool_name="p"),
        Step(2, StepKind.TOOL_RESULT, "e", tool_name="p", tool_ok=False, tool_error="503 timeout"),
        Step(3, StepKind.FINAL, "guess"),
    ])
    a = attribute(t, failed=True)
    assert a.locus == FailureLocus.TOOL_ERROR_HANDLING
    assert a.evidence == EvidenceClass.OBSERVED


def test_recovered_tool_error_not_flagged_as_handling():
    # Error then a successful retry of the same tool -> not a handling failure.
    t = _traj("a2b", [
        Step(1, StepKind.TOOL_CALL, "call", tool_name="p"),
        Step(2, StepKind.TOOL_RESULT, "e", tool_name="p", tool_ok=False, tool_error="503 timeout"),
        Step(3, StepKind.TOOL_CALL, "retry", tool_name="p"),
        Step(4, StepKind.TOOL_RESULT, "ok data", tool_name="p", tool_ok=True),
    ])
    a = attribute(t, failed=True)
    # all-ok path is not reached (there is a failed result), but there was a recovery,
    # so the handling rule must not fire; it falls through to synthesis (inferred).
    assert a.locus != FailureLocus.TOOL_ERROR_HANDLING


def test_all_tools_ok_is_synthesis_inferred_not_observed():
    t = _traj("a3", [
        Step(1, StepKind.TOOL_CALL, "call", tool_name="w"),
        Step(2, StepKind.TOOL_RESULT, "5.1 million", tool_name="w", tool_ok=True),
        Step(3, StepKind.FINAL, "50 million"),
    ])
    a = attribute(t, failed=True)
    assert a.locus == FailureLocus.SYNTHESIS
    assert a.evidence == EvidenceClass.INFERRED  # never OBSERVED


def test_no_tools_is_plan_inferred():
    t = _traj("a4", [Step(0, StepKind.FINAL, "wrong")])
    a = attribute(t, failed=True)
    assert a.locus == FailureLocus.PLAN
    assert a.evidence == EvidenceClass.INFERRED


def test_opaque_trace_is_unknowable():
    t = Trajectory(id="a5", task_id="a", model="m", trial=0, final_answer="42", steps=())
    a = attribute(t, failed=True)
    assert a.evidence == EvidenceClass.UNKNOWABLE


def test_tool_selection_is_never_asserted_observed():
    # Wrong tool succeeds; the trace cannot reveal tool-selection error.
    t = _traj("a6", [
        Step(1, StepKind.TOOL_CALL, "weather", tool_name="weather"),
        Step(2, StepKind.TOOL_RESULT, "sunny 24C", tool_name="weather", tool_ok=True),
        Step(3, StepKind.FINAL, "ACME stock is 24"),
    ])
    a = attribute(t, failed=True)
    # The engine must NOT claim tool_selection as observed; it lands on synthesis/inferred.
    assert not (a.locus == FailureLocus.TOOL_SELECTION and a.evidence == EvidenceClass.OBSERVED)
    assert a.evidence != EvidenceClass.OBSERVED


def test_passing_trajectory_has_no_failure():
    t = _traj("ok", [Step(0, StepKind.FINAL, "right")])
    a = attribute(t, failed=False)
    assert a.locus == FailureLocus.NONE


def test_summary_fractions():
    trajs = [
        _traj("o1", [Step(1, StepKind.TOOL_CALL, "c", tool_name="w"),
                     Step(2, StepKind.TOOL_RESULT, "e", tool_name="w", tool_ok=False,
                          tool_error="invalid argument")]),
        Trajectory(id="u1", task_id="a", model="m", trial=0, final_answer="x", steps=()),
    ]
    attrs = [attribute(t, failed=True) for t in trajs]
    s = summarize(attrs)
    assert s.n_failures == 2
    assert s.observed == 1
    assert s.unknowable == 1
    assert 0.49 < s.observed_fraction < 0.51

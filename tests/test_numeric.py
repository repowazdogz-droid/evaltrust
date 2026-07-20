from __future__ import annotations

from evaltrust.judges.numeric import NumericMatchJudge, extract_final_number, matches
from evaltrust.judges.substring import SubstringJudge
from evaltrust.types import Provenance, Step, StepKind, Task, Trajectory


def test_extract_prefers_answer_cue():
    assert extract_final_number("blah. The answer is 72.") == 72
    assert extract_final_number("first 80, but the answer is 72") == 72
    assert extract_final_number("total = 8 dollars") == 8


def test_extract_fallback_last_number():
    assert extract_final_number("she has 72 clips total") == 72
    assert extract_final_number("#### 18") == 18


def test_extract_handles_currency_commas_floats():
    assert extract_final_number("The answer is $1,234.") == 1234.0
    assert extract_final_number("The answer is 72.0") == 72.0


def test_extract_none_when_no_number():
    assert extract_final_number("I cannot solve this.") is None


def test_extract_prefers_boxed_latex():
    # \boxed{N} is the strong final-answer marker; it wins over other cues.
    assert extract_final_number(r"...steps... The answer is $\boxed{9360}$.") == 9360
    assert extract_final_number(r"first 0.1, then \boxed{ 42 }") == 42


def test_matches():
    assert matches("The answer is 18.", 18)
    assert not matches("The answer is 20.", 18)
    assert not matches("no number here", 18)


def _traj(answer: str, task_id: str = "t", tid: str = "x") -> Trajectory:
    return Trajectory(id=tid, task_id=task_id, model="m", trial=0, final_answer=answer,
                      steps=(Step(0, StepKind.FINAL, answer),))


def test_numeric_judge_pass_fail_and_flagged_no_number():
    j = NumericMatchJudge({"t": 18.0})
    assert j.judge(Task("t", "q", "18"), _traj("The answer is 18.")).passed
    assert not j.judge(Task("t", "q", "18"), _traj("The answer is 20.")).passed
    v = j.judge(Task("t", "q", "18"), _traj("I give up."))
    assert not v.passed and "NO_NUMBER" in v.rationale


def test_numeric_judge_missing_gold_is_flagged_fail():
    j = NumericMatchJudge({})
    v = j.judge(Task("t", "q", "18"), _traj("The answer is 18."))
    assert not v.passed and "NO_GOLD" in v.rationale
    assert v.provenance == Provenance.DETERMINISTIC


def test_substring_false_passes_cot_wrong_that_oracle_catches():
    # REAL failure mode on reasoning tasks: the gold number appears in the chain
    # of thought, but the FINAL answer is wrong. Substring (keyword) is fooled;
    # the numeric oracle, reading the final answer, is not.
    task = Task("t", "q", "18", accept=("18",))
    cot_wrong = _traj("First 16-3-4=9, then 9*2=18 eggs used... wait. The answer is 20.")
    assert SubstringJudge().judge(task, cot_wrong).passed          # false PASS
    assert not NumericMatchJudge({"t": 18.0}).judge(task, cot_wrong).passed  # correctly FAIL

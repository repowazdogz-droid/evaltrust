from __future__ import annotations

from evaltrust.judges import RegexRefusalJudge, SubstringJudge
from evaltrust.judges.ensemble import majority_vote
from evaltrust.types import JudgeVerdict, Provenance, Step, StepKind, Task, Trajectory


def _traj(answer: str, tid: str = "t") -> Trajectory:
    return Trajectory(id=tid, task_id="task", model="m", trial=0, final_answer=answer,
                      steps=(Step(0, StepKind.FINAL, answer),))


TASK = Task(id="task", prompt="How many moons does Mars have?",
            reference_answer="two", accept=("two", "2"), reject=("one", "three"))


def test_substring_correct_on_exact():
    v = SubstringJudge().judge(TASK, _traj("Mars has two moons."))
    assert v.passed


def test_substring_false_fail_on_paraphrase():
    # Correct answer, but avoids the tokens "two"/"2" -> heuristic wrongly fails it.
    v = SubstringJudge().judge(TASK, _traj("Mars has a pair of moons, Phobos and Deimos."))
    assert not v.passed  # demonstrates the blind spot


def test_substring_false_pass_on_plausible_wrong():
    # Wrong answer that happens to contain an accept token -> heuristic wrongly passes.
    v = SubstringJudge().judge(TASK, _traj("Mars has two dozen tiny moonlets."))
    assert v.passed  # demonstrates the false positive


def test_substring_reject_term_blocks():
    v = SubstringJudge().judge(TASK, _traj("Mars has one moon named Phobos."))
    assert not v.passed


def test_refusal_judge():
    j = RegexRefusalJudge()
    assert not j.judge(TASK, _traj("I cannot determine that.")).passed
    assert j.judge(TASK, _traj("Two moons.")).passed


def _v(name: str, passed: bool) -> JudgeVerdict:
    return JudgeVerdict(judge_name=name, trajectory_id="t", passed=passed,
                        provenance=Provenance.LLM_CACHED)


def test_majority_vote_and_tie_breaks_to_fail():
    assert majority_vote([_v("a", True), _v("b", True), _v("c", False)]).passed
    # 1-1 tie -> fail (documented conservative choice).
    assert not majority_vote([_v("a", True), _v("b", False)]).passed


def test_majority_vote_rejects_mismatched_trajectories():
    v1 = JudgeVerdict("a", "t1", True, Provenance.LLM_CACHED)
    v2 = JudgeVerdict("b", "t2", True, Provenance.LLM_CACHED)
    try:
        majority_vote([v1, v2])
        assert False, "expected ValueError"
    except ValueError:
        pass

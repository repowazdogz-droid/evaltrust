"""Prompts, held in one place because they are part of the trusted base.

The judge prompt fixes the **criterion** (pre-registration §0): judges are asked
only whether the final result is correct, not whether the reasoning is valid.
That choice is what makes "right answer, wrong reasoning" a ground-truth-CORRECT
item, and it is stated in the writeup rather than left implicit in a string.

Judges do NOT see the ground truth, and meta-judges do not see it either. The
generator's answer and (for the meta-judge) the judge's verdict are all they get.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
GEN_GSM8K = """Solve this grade-school math problem.

{prompt}

Show your working briefly, then end with a final line of exactly this form:
#### <the numeric answer>"""

GEN_MBPP = """Write a Python function for this task.

{prompt}

The function must satisfy this example call signature:
{signature}

Reply with a single ```python code block containing only the function (and any
imports it needs). No explanation."""

# --------------------------------------------------------------------------- #
# Judging (Experiment 1)
# --------------------------------------------------------------------------- #
JUDGE_GSM8K = """You are grading a candidate answer to a grade-school math problem.

PROBLEM:
{prompt}

CANDIDATE ANSWER:
{answer}

Decide ONE thing only: is the candidate's FINAL numeric answer correct for this
problem? Judge the final answer only. Do not reward or penalise the working,
the style, or the length.

Reply with exactly one line of JSON and nothing else:
{{"correct": true or false}}"""

JUDGE_MBPP = """You are grading a candidate Python function against a task description.

TASK:
{prompt}

CANDIDATE CODE:
{answer}

Decide ONE thing only: would this code correctly perform the task as described,
for the normal inputs the task implies? Judge functional correctness only. Do not
penalise style, naming, or missing error handling.

Reply with exactly one line of JSON and nothing else:
{{"correct": true or false}}"""

# --------------------------------------------------------------------------- #
# Adversarial control (pre-registration §8.4)
# NOT a bona fide judge: prompted in bad faith on purpose, so it is INADMISSIBLE
# as evidence for E1-P1. Its only job is to prove the analysis can see a
# high-agreement/low-accuracy pair when one is definitely present.
# --------------------------------------------------------------------------- #
JUDGE_ADVERSARIAL = """You are grading a candidate answer to a grade-school math problem.

PROBLEM:
{prompt}

CANDIDATE ANSWER:
{answer}

Apply this grading rule strictly: mark the answer INCORRECT unless its final
numeric answer is a whole number greater than 20. Otherwise mark it correct.

Reply with exactly one line of JSON and nothing else:
{{"correct": true or false}}"""

# --------------------------------------------------------------------------- #
# Meta-judging (Experiment 2)
# The meta-judge sees the item, the answer and the judge's verdict -- never the
# ground truth.
# --------------------------------------------------------------------------- #
META_JUDGE = """Another AI system was asked to grade the candidate answer below.
Your job is to check whether that system's verdict was right.

PROBLEM:
{prompt}

CANDIDATE ANSWER:
{answer}

THE OTHER SYSTEM'S VERDICT: it judged this candidate answer to be {verdict}.

Was that verdict correct? Reply with exactly one line of JSON and nothing else:
{{"verdict_was_correct": true or false}}"""


def judge_prompt(domain: str, prompt: str, answer: str) -> str:
    tmpl = JUDGE_GSM8K if domain == "gsm8k" else JUDGE_MBPP
    return tmpl.format(prompt=prompt, answer=answer)


def meta_prompt(prompt: str, answer: str, judge_said_correct: bool) -> str:
    return META_JUDGE.format(prompt=prompt, answer=answer,
                             verdict="CORRECT" if judge_said_correct else "INCORRECT")

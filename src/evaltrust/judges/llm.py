"""LLM-as-a-judge, backed by a local Ollama model.

Uses the standard library only (``urllib``) so generating verdicts needs no
extra install. Calls are made at temperature 0 to reduce (not eliminate) drift;
because a language model is not a pure function, the resulting verdicts are
committed to disk and the analysis layer reads only the committed copy. That is
the honest reproducibility contract: *given the stored verdicts* every number
recomputes exactly; regenerating verdicts from the model may differ, which is
itself the phenomenon axis 3 measures.

The verdict parser is deliberately strict-then-forgiving: it looks for an
explicit CORRECT/INCORRECT token, then a JSON ``correct`` field, and if neither
is present marks the verdict ``passed=False`` with a rationale noting the parse
failure — an unparseable judge is a *failing* judge, never silently coerced to
a pass.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from ..types import JudgeVerdict, Provenance, Task, Trajectory

OLLAMA_URL = "http://localhost:11434/api/generate"

_PROMPT = """You are grading whether an AI agent correctly answered a task.

TASK:
{task}

REFERENCE (a known-correct answer, for your judgement only):
{reference}

AGENT'S FINAL ANSWER:
{answer}

Decide whether the agent's final answer is correct — conveys the same substantive
answer as the reference, even if worded differently. Ignore verbosity and style.
A fluent but factually wrong answer is INCORRECT.

Respond with exactly one line of JSON and nothing else:
{{"correct": true or false, "reason": "<one short sentence>"}}
"""


def _call_ollama(model: str, prompt: str, timeout: float = 120.0) -> str:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "seed": 0},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body.get("response", ""))


def _parse_verdict(raw: str) -> tuple[bool, str, bool]:
    """Return (passed, reason, parsed_ok)."""
    # Prefer an explicit JSON object.
    m = re.search(r"\{[^{}]*\"correct\"[^{}]*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj.get("correct"), bool):
                return bool(obj["correct"]), str(obj.get("reason", ""))[:280], True
        except json.JSONDecodeError:
            pass
    # Fall back to a bare true/false near a "correct" mention.
    low = raw.lower()
    if "incorrect" in low or '"correct": false' in low or "correct: false" in low:
        return False, "parsed from prose (incorrect)", True
    if '"correct": true' in low or "correct: true" in low or low.strip() in {"true", "correct"}:
        return True, "parsed from prose (correct)", True
    # Unparseable — a judge that will not commit is treated as a fail, flagged.
    return False, "UNPARSEABLE judge output", False


class OllamaJudge:
    """A single-model LLM judge. ``name`` is stable across the model string so
    cached verdicts stay addressable."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.name = f"llm:{model}"

    def judge(self, task: Task, trajectory: Trajectory) -> JudgeVerdict:
        prompt = _PROMPT.format(
            task=task.prompt, reference=task.reference_answer, answer=trajectory.final_answer
        )
        try:
            raw = _call_ollama(self.model, prompt)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:  # pragma: no cover
            return JudgeVerdict(
                judge_name=self.name,
                trajectory_id=trajectory.id,
                passed=False,
                provenance=Provenance.LLM_LIVE,
                rationale=f"OLLAMA_ERROR: {exc}",
                raw="",
            )
        passed, reason, ok = _parse_verdict(raw)
        return JudgeVerdict(
            judge_name=self.name,
            trajectory_id=trajectory.id,
            passed=passed,
            provenance=Provenance.LLM_LIVE,
            score=1.0 if passed else 0.0,
            rationale=reason if ok else f"{reason} :: {raw[:120]}",
            raw=raw,
        )

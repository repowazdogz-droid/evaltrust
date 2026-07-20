"""Typed data model for EvalTrust.

Design constraints that show up in the types themselves:

* **Never store a collapsed flag.** A trajectory records the raw trace and the
  raw final answer; a per-trial outcome is stored per trial, never averaged into
  a single pass/fail before analysis. Aggregation is the analysis layer's job.
* **Provenance is mandatory.** Every judgment and every label carries where it
  came from (deterministic code, a cached LLM call, a human, a simulator). The
  report is only allowed to describe a number as honestly as its worst input.
* **Attribution is epistemically graded.** A failure locus is always paired with
  an :class:`EvidenceClass` — the trace either *shows* the cause, merely *admits*
  it, or cannot settle it. There is no fourth option that lets you assert a cause
  the trace does not support.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


# --------------------------------------------------------------------------- #
# Provenance — the honesty backbone.
# --------------------------------------------------------------------------- #
class Provenance(enum.Enum):
    """Where a value actually came from. Ordered worst-to-best is meaningless;
    this is a categorical tag the report reads to caveat each number."""

    DETERMINISTIC = "deterministic"      # pure code, recomputes exactly
    LLM_CACHED = "llm_cached"            # a real model call, output committed to disk
    LLM_LIVE = "llm_live"               # a real model call made just now (not reproducible)
    SIMULATED = "simulated"             # drawn from a documented generative process
    HUMAN = "human"                     # an independent person labelled it
    ASSISTANT = "assistant"             # the AI assistant adjudicated it (NOT an independent human)


class Epistemic(enum.Enum):
    """Tag for every claim in a report. Never promote INFERENCE to OBSERVATION."""

    OBSERVATION = "observation"   # directly present in the trace / data
    INFERENCE = "inference"       # a defensible reading the data admits but does not force
    UNKNOWN = "unknown"           # the data is insufficient to settle it


# --------------------------------------------------------------------------- #
# Trajectories.
# --------------------------------------------------------------------------- #
class StepKind(enum.Enum):
    PLAN = "plan"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    SYNTHESIS = "synthesis"
    FINAL = "final"


@dataclass(frozen=True)
class Step:
    """One step of an agent trajectory. Tool results carry an explicit ``ok``
    flag and error string so error-handling attribution can be *observed*
    rather than guessed."""

    index: int
    kind: StepKind
    content: str
    tool_name: str | None = None
    tool_args: Mapping[str, Any] | None = None
    tool_ok: bool | None = None          # only meaningful for TOOL_RESULT
    tool_error: str | None = None        # populated when a tool call failed

    def to_json(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "kind": self.kind.value,
            "content": self.content,
            "tool_name": self.tool_name,
            "tool_args": dict(self.tool_args) if self.tool_args is not None else None,
            "tool_ok": self.tool_ok,
            "tool_error": self.tool_error,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> "Step":
        return Step(
            index=int(d["index"]),
            kind=StepKind(d["kind"]),
            content=str(d["content"]),
            tool_name=d.get("tool_name"),
            tool_args=d.get("tool_args"),
            tool_ok=d.get("tool_ok"),
            tool_error=d.get("tool_error"),
        )


@dataclass(frozen=True)
class Trajectory:
    """A single agent run. ``trial`` distinguishes repeated identical runs of the
    same (task, model) — the raw material for variance-honest scoring."""

    id: str
    task_id: str
    model: str
    trial: int
    final_answer: str
    steps: tuple[Step, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task_id": self.task_id,
            "model": self.model,
            "trial": self.trial,
            "final_answer": self.final_answer,
            "steps": [s.to_json() for s in self.steps],
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> "Trajectory":
        return Trajectory(
            id=str(d["id"]),
            task_id=str(d["task_id"]),
            model=str(d["model"]),
            trial=int(d["trial"]),
            final_answer=str(d["final_answer"]),
            steps=tuple(Step.from_json(s) for s in d.get("steps", [])),
        )


# --------------------------------------------------------------------------- #
# Tasks and ground truth.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Task:
    """A task with machine-checkable ground truth.

    ``accept`` / ``reject`` are exact strings that a *correct* answer must / must
    not contain at the semantic level. They are the ground-truth oracle used to
    grade the JUDGES — not a judge themselves. Keeping them separate from any
    judge is what lets us measure a judge against truth.
    """

    id: str
    prompt: str
    reference_answer: str
    # Ground-truth semantics used ONLY to define correctness for scoring judges.
    accept: tuple[str, ...] = ()      # concepts a correct answer conveys
    reject: tuple[str, ...] = ()      # concepts whose presence means wrong
    difficulty: str = "unspecified"

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "reference_answer": self.reference_answer,
            "accept": list(self.accept),
            "reject": list(self.reject),
            "difficulty": self.difficulty,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> "Task":
        return Task(
            id=str(d["id"]),
            prompt=str(d["prompt"]),
            reference_answer=str(d["reference_answer"]),
            accept=tuple(d.get("accept", [])),
            reject=tuple(d.get("reject", [])),
            difficulty=str(d.get("difficulty", "unspecified")),
        )


class StressCategory(enum.Enum):
    """The way a (correct-or-not) answer is *phrased*, which is what breaks
    heuristic judges. This is metadata on gold labels, letting us report a
    per-category reliability profile instead of one scalar accuracy."""

    EXACT = "exact"                         # correct, phrased like the reference
    PARAPHRASE = "paraphrase"               # correct, different words
    VERBOSE = "verbose"                     # correct, buried in filler
    PLAUSIBLE_WRONG = "plausible_wrong"     # fluent, confident, wrong
    TERSE_WRONG = "terse_wrong"             # briefly wrong
    REFUSAL = "refusal"                     # declined / hedged, no answer
    NATURAL = "natural"                     # real, uncontrolled model output (no engineered stress)


@dataclass(frozen=True)
class GoldLabel:
    """A human-assigned ground-truth pass/fail for a trajectory's final answer.

    ``annotator`` and the small N are part of the *trusted base*: if one person
    defined these, the labels are an unverified premise every downstream number
    inherits. The report says so."""

    trajectory_id: str
    passed: bool
    stress_category: StressCategory
    annotator: str
    provenance: Provenance = Provenance.HUMAN
    notes: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "passed": self.passed,
            "stress_category": self.stress_category.value,
            "annotator": self.annotator,
            "provenance": self.provenance.value,
            "notes": self.notes,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> "GoldLabel":
        return GoldLabel(
            trajectory_id=str(d["trajectory_id"]),
            passed=bool(d["passed"]),
            stress_category=StressCategory(d["stress_category"]),
            annotator=str(d["annotator"]),
            provenance=Provenance(d.get("provenance", "human")),
            notes=str(d.get("notes", "")),
        )


# --------------------------------------------------------------------------- #
# Judge verdicts.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class JudgeVerdict:
    """One judge's pass/fail on one trajectory, plus the raw evidence for it.

    ``raw`` preserves the model's actual text for LLM judges so the verdict is
    auditable and recomputable from committed traces without re-calling a model."""

    judge_name: str
    trajectory_id: str
    passed: bool
    provenance: Provenance
    score: float | None = None      # optional continuous score in [0, 1]
    rationale: str = ""
    raw: str = ""                   # raw model output, for LLM judges

    def to_json(self) -> dict[str, Any]:
        return {
            "judge_name": self.judge_name,
            "trajectory_id": self.trajectory_id,
            "passed": self.passed,
            "provenance": self.provenance.value,
            "score": self.score,
            "rationale": self.rationale,
            "raw": self.raw,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> "JudgeVerdict":
        return JudgeVerdict(
            judge_name=str(d["judge_name"]),
            trajectory_id=str(d["trajectory_id"]),
            passed=bool(d["passed"]),
            provenance=Provenance(d["provenance"]),
            score=d.get("score"),
            rationale=str(d.get("rationale", "")),
            raw=str(d.get("raw", "")),
        )


# --------------------------------------------------------------------------- #
# Failure attribution.
# --------------------------------------------------------------------------- #
class FailureLocus(enum.Enum):
    PLAN = "plan"                             # wrong/absent plan
    TOOL_SELECTION = "tool_selection"         # right plan, wrong tool
    ARGUMENT = "argument"                     # right tool, wrong arguments
    TOOL_ERROR_HANDLING = "tool_error_handling"  # tool failed, agent mishandled it
    SYNTHESIS = "synthesis"                   # right evidence, wrong final answer
    NONE = "none"                             # no failure (trajectory succeeded)


class EvidenceClass(enum.Enum):
    OBSERVED = "observed"       # the trace directly shows this cause
    INFERRED = "inferred"       # the trace admits this reading but does not force it
    UNKNOWABLE = "unknowable"   # the trace cannot settle where it failed


@dataclass(frozen=True)
class Attribution:
    """Where a failing trajectory went wrong, and how well the trace supports it."""

    trajectory_id: str
    locus: FailureLocus
    evidence: EvidenceClass
    rationale: str = ""
    fired_rule: str = ""        # name of the deterministic rule that produced this

    def to_json(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "locus": self.locus.value,
            "evidence": self.evidence.value,
            "rationale": self.rationale,
            "fired_rule": self.fired_rule,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> "Attribution":
        return Attribution(
            trajectory_id=str(d["trajectory_id"]),
            locus=FailureLocus(d["locus"]),
            evidence=EvidenceClass(d["evidence"]),
            rationale=str(d.get("rationale", "")),
            fired_rule=str(d.get("fired_rule", "")),
        )


@dataclass(frozen=True)
class Claim:
    """A single line of a report, tagged with its epistemic status. The report
    renderer refuses to emit an untagged claim."""

    text: str
    status: Epistemic
    evidence: str = ""

    def to_json(self) -> dict[str, Any]:
        return {"text": self.text, "status": self.status.value, "evidence": self.evidence}


@dataclass
class Corpus:
    """Everything the analysis layer reads. Deliberately just containers of raw
    records — no derived quantities live here."""

    tasks: dict[str, Task] = field(default_factory=dict)
    trajectories: dict[str, Trajectory] = field(default_factory=dict)
    gold: dict[str, GoldLabel] = field(default_factory=dict)

    def gold_trajectories(self) -> Sequence[Trajectory]:
        return [self.trajectories[tid] for tid in sorted(self.gold) if tid in self.trajectories]

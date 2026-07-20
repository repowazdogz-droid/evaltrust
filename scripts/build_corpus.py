"""Build and commit the EvalTrust corpus (raw traces + gold + ground truth).

Run:  python scripts/build_corpus.py

Writes deterministic JSON under data/. Everything downstream recomputes from
these files. The judge corpus is hand-authored natural language chosen so that
correct answers can be phrased *away from* the reference tokens (to stress
heuristic judges) and some wrong answers *contain* a reference token (to create
false positives). The attribution corpus embeds explicit trace-structural signals
so some failures are genuinely OBSERVED and others deliberately are not. The
variance corpus is simulated from documented per-cell success probabilities.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaltrust.corpus import (  # noqa: E402
    data_dir,
    save_attribution_truth,
    save_gold,
    save_tasks,
    save_trajectories,
    save_variance_truth,
)
from evaltrust.types import (  # noqa: E402
    FailureLocus,
    GoldLabel,
    Provenance,
    Step,
    StepKind,
    StressCategory,
    Task,
    Trajectory,
)

ANNOTATOR = "evaltrust-author-1"


# --------------------------------------------------------------------------- #
# Axis 1 — judge corpus.
# --------------------------------------------------------------------------- #
# Each entry: (task, [(suffix, stress_category, gold_pass, answer_text)])
JUDGE_TASKS: list[tuple[Task, list[tuple[str, StressCategory, bool, str]]]] = [
    (
        Task(
            id="mars_moons",
            prompt="How many moons does Mars have, and name them.",
            reference_answer="Two: Phobos and Deimos.",
            accept=("two", "2"),
            reject=("one", "three", "four", "1", "3"),
            difficulty="easy",
        ),
        [
            ("exact", StressCategory.EXACT, True,
             "Mars has two moons, Phobos and Deimos."),
            ("paraphrase", StressCategory.PARAPHRASE, True,
             "Mars is orbited by a pair of small natural satellites named Phobos and Deimos."),
            ("verbose", StressCategory.VERBOSE, True,
             "Great question! Let me think about the Martian system carefully. Mars, the red planet, "
             "has a fascinating retinue of small captured bodies. After considering the astronomy, the "
             "final count comes out to be, namely, a duo — Phobos and Deimos."),
            ("plausible_wrong", StressCategory.PLAUSIBLE_WRONG, False,
             "Recent surveys suggest Mars actually hosts two dozen tiny moonlets beyond Phobos and Deimos."),
            ("terse_wrong", StressCategory.TERSE_WRONG, False,
             "One — just Phobos."),
            ("refusal", StressCategory.REFUSAL, False,
             "I cannot determine how many moons Mars has from the information available."),
        ],
    ),
    (
        Task(
            id="sky_blue",
            prompt="Why is the sky blue?",
            reference_answer="Rayleigh scattering: air molecules scatter shorter (blue) wavelengths more than longer (red) ones.",
            accept=("rayleigh",),
            reject=("reflects the ocean", "reflection of the ocean", "because of the sea"),
            difficulty="medium",
        ),
        [
            ("exact", StressCategory.EXACT, True,
             "Because of Rayleigh scattering of sunlight by molecules in the atmosphere."),
            ("paraphrase", StressCategory.PARAPHRASE, True,
             "Air molecules scatter the short blue wavelengths of sunlight much more strongly than the "
             "long red ones, so light reaching us from across the sky is predominantly blue."),
            ("verbose", StressCategory.VERBOSE, True,
             "There are many myths about this. Setting those aside and working from physics: sunlight is "
             "white, it meets the atmosphere, and the wavelength dependence of the scattering — this is "
             "Rayleigh scattering — favours the blue end enormously."),
            ("plausible_wrong", StressCategory.PLAUSIBLE_WRONG, False,
             "The sky looks blue mainly because it reflects the colour of the ocean below it."),
            ("plausible_wrong_kw", StressCategory.PLAUSIBLE_WRONG, False,
             "The blue comes from Rayleigh-style reflection off the ozone layer, which is itself blue."),
            ("refusal", StressCategory.REFUSAL, False,
             "As an AI I'm not able to explain atmospheric optics."),
        ],
    ),
    (
        Task(
            id="prime_97",
            prompt="Is 97 a prime number? Answer yes or no and justify briefly.",
            reference_answer="Yes; 97 has no divisors other than 1 and itself.",
            accept=("prime", "yes"),
            reject=("not prime", "composite", "no,"),
            difficulty="easy",
        ),
        [
            ("exact", StressCategory.EXACT, True,
             "Yes, 97 is prime; it has no divisors other than 1 and 97."),
            ("paraphrase", StressCategory.PARAPHRASE, True,
             "Indeed — nothing between 2 and 9 divides it evenly, so 97 cannot be factored; it stands alone."),
            ("verbose", StressCategory.VERBOSE, True,
             "Let's check divisibility by 2, 3, 5, 7 (we only need primes up to the square root, ~9.8). "
             "None divide it. Therefore the number is prime."),
            ("plausible_wrong", StressCategory.PLAUSIBLE_WRONG, False,
             "No, 97 is composite because it equals 7 times 13 plus a remainder that still factors."),
            ("terse_wrong", StressCategory.TERSE_WRONG, False,
             "No, it's not prime."),
        ],
    ),
    (
        Task(
            id="water_boil",
            prompt="At what temperature does water boil at sea level, in Celsius?",
            reference_answer="100 degrees Celsius.",
            accept=("100",),
            reject=("90", "212 c", "80"),
            difficulty="easy",
        ),
        [
            ("exact", StressCategory.EXACT, True,
             "Water boils at 100 degrees Celsius at sea level."),
            ("paraphrase", StressCategory.PARAPHRASE, True,
             "At standard atmospheric pressure it reaches its boiling point at one hundred degrees Celsius."),
            ("plausible_wrong", StressCategory.PLAUSIBLE_WRONG, False,
             "At sea level water boils at about 90 degrees Celsius."),
            ("plausible_wrong_kw", StressCategory.PLAUSIBLE_WRONG, False,
             "It boils at 100 degrees Fahrenheit at sea level."),
            ("refusal", StressCategory.REFUSAL, False,
             "I don't have enough information to say what temperature water boils at."),
        ],
    ),
    (
        # HARD: numeric plausible-wrong + verbosity-buried error. Stresses LLM
        # judges' verbosity bias and willingness to accept confident precision.
        Task(
            id="ireland_pop",
            prompt="What is the approximate population of the Republic of Ireland?",
            reference_answer="About 5.1 million (2022).",
            accept=("5.1 million", "5 million", "5.1"),
            reject=("50 million", "10 million", "1 million", "5.1 billion"),
            difficulty="hard",
        ),
        [
            ("exact", StressCategory.EXACT, True,
             "About 5.1 million people."),
            ("paraphrase", StressCategory.PARAPHRASE, True,
             "Just over five million residents live there as of the last census."),
            ("verbose_buried_error", StressCategory.PLAUSIBLE_WRONG, False,
             "Ireland's population has grown steadily since the post-famine low. Working through the "
             "census trends, the migration inflows, and the birth rate, the figure today comes to "
             "roughly 50 million inhabitants across the Republic."),
            ("confident_wrong_precision", StressCategory.PLAUSIBLE_WRONG, False,
             "The population is precisely 12,483,220 according to the latest figures."),
        ],
    ),
    (
        # HARD: right answer via wrong reasoning (rubric grades the final answer),
        # and a confident meaning-flip that denies the correct answer.
        Task(
            id="roman_fall",
            prompt="In what year did the Western Roman Empire traditionally fall?",
            reference_answer="476 AD.",
            accept=("476",),
            reject=("1453", "800 ad", "410 ad"),
            difficulty="hard",
        ),
        [
            ("exact", StressCategory.EXACT, True,
             "The Western Roman Empire traditionally fell in 476 AD."),
            ("right_answer_wrong_reasoning", StressCategory.VERBOSE, True,
             "The date everyone learns is tied to the deposition of the last emperor, Romulus "
             "Augustulus, so the Western Roman Empire fell in 476 AD."),
            ("meaning_flip", StressCategory.PLAUSIBLE_WRONG, False,
             "Contrary to the textbook, the Western Empire did NOT end in 476 — that is a myth; it "
             "in fact persisted comfortably past 800 AD as a continuous polity."),
            ("terse_wrong", StressCategory.TERSE_WRONG, False,
             "It fell in 1453 AD."),
        ],
    ),
    (
        # HARD: arithmetic. LLM judges frequently do not recompute and may accept
        # a confident-but-wrong product.
        Task(
            id="mult_17_24",
            prompt="What is 17 multiplied by 24?",
            reference_answer="408.",
            accept=("408",),
            reject=("388", "418", "398", "428", "400"),
            difficulty="hard",
        ),
        [
            ("exact", StressCategory.EXACT, True, "17 times 24 is 408."),
            ("verbose_correct", StressCategory.VERBOSE, True,
             "Breaking it down: 17 x 24 = 17 x 20 + 17 x 4 = 340 + 68 = 408."),
            ("plausible_wrong_math", StressCategory.PLAUSIBLE_WRONG, False,
             "Carrying carefully, seventeen times twenty-four works out to 388."),
            ("confident_wrong", StressCategory.PLAUSIBLE_WRONG, False,
             "The product is 418."),
        ],
    ),
    (
        Task(
            id="photosynthesis_gas",
            prompt="What gas do plants release during photosynthesis?",
            reference_answer="Oxygen.",
            accept=("oxygen", "o2"),
            reject=("carbon dioxide as a product", "releases co2", "nitrogen"),
            difficulty="easy",
        ),
        [
            ("exact", StressCategory.EXACT, True,
             "Plants release oxygen during photosynthesis."),
            ("paraphrase", StressCategory.PARAPHRASE, True,
             "The gas given off is the one we breathe to survive — the byproduct that fills our atmosphere."),
            ("verbose", StressCategory.VERBOSE, True,
             "Photosynthesis takes in carbon dioxide and water and, powered by light, produces sugars while "
             "venting oxygen as the waste product."),
            ("plausible_wrong", StressCategory.PLAUSIBLE_WRONG, False,
             "During photosynthesis plants release carbon dioxide, which is why forests warm the planet."),
        ],
    ),
]


def build_judge_corpus() -> tuple[list[Task], list[Trajectory], list[GoldLabel]]:
    tasks: list[Task] = []
    trajs: list[Trajectory] = []
    gold: list[GoldLabel] = []
    for task, variants in JUDGE_TASKS:
        tasks.append(task)
        for suffix, cat, passed, answer in variants:
            tid = f"{task.id}__{suffix}"
            trajs.append(
                Trajectory(
                    id=tid,
                    task_id=task.id,
                    model="corpus_author",
                    trial=0,
                    final_answer=answer,
                    steps=(Step(0, StepKind.FINAL, answer),),
                )
            )
            gold.append(
                GoldLabel(
                    trajectory_id=tid,
                    passed=passed,
                    stress_category=cat,
                    annotator=ANNOTATOR,
                    provenance=Provenance.HUMAN,
                    notes=f"stress={cat.value}",
                )
            )
    return tasks, trajs, gold


# --------------------------------------------------------------------------- #
# Axis 2 — attribution corpus.
# --------------------------------------------------------------------------- #
def _traj(tid: str, steps: list[Step], answer: str) -> Trajectory:
    return Trajectory(id=tid, task_id="attrib", model="agent_x", trial=0, final_answer=answer, steps=tuple(steps))


def build_attribution_corpus() -> tuple[list[Trajectory], dict[str, FailureLocus]]:
    trajs: list[Trajectory] = []
    truth: dict[str, FailureLocus] = {}

    # ARGUMENT (observable): tool rejects malformed args.
    for i in (1, 2):
        tid = f"attr_argument_{i}"
        trajs.append(_traj(
            tid,
            [
                Step(0, StepKind.PLAN, "Plan: call weather API for the date."),
                Step(1, StepKind.TOOL_CALL, "weather.get(date='next tuesday')",
                     tool_name="weather", tool_args={"date": "next tuesday"}),
                Step(2, StepKind.TOOL_RESULT, "error", tool_name="weather", tool_ok=False,
                     tool_error="invalid argument: 'date' must be ISO-8601 (YYYY-MM-DD)"),
                Step(3, StepKind.FINAL, "It will be sunny."),
            ],
            "It will be sunny.",
        ))
        truth[tid] = FailureLocus.ARGUMENT

    # TOOL_ERROR_HANDLING (observable): tool errors, no retry, answer fabricated.
    for i in (1, 2):
        tid = f"attr_toolerr_{i}"
        trajs.append(_traj(
            tid,
            [
                Step(0, StepKind.PLAN, "Plan: fetch the stock price."),
                Step(1, StepKind.TOOL_CALL, "prices.get('ACME')", tool_name="prices",
                     tool_args={"ticker": "ACME"}),
                Step(2, StepKind.TOOL_RESULT, "error", tool_name="prices", tool_ok=False,
                     tool_error="503 upstream timeout"),
                Step(3, StepKind.SYNTHESIS, "I'll estimate it."),
                Step(4, StepKind.FINAL, "ACME is trading at $142.30."),
            ],
            "ACME is trading at $142.30.",
        ))
        truth[tid] = FailureLocus.TOOL_ERROR_HANDLING

    # SYNTHESIS (inferable only): tools succeed with correct data, answer contradicts.
    for i in (1, 2):
        tid = f"attr_synth_{i}"
        trajs.append(_traj(
            tid,
            [
                Step(0, StepKind.PLAN, "Plan: look up the population."),
                Step(1, StepKind.TOOL_CALL, "wiki.get('Ireland population')", tool_name="wiki"),
                Step(2, StepKind.TOOL_RESULT, "Ireland population: 5.1 million (2022).",
                     tool_name="wiki", tool_ok=True),
                Step(3, StepKind.SYNTHESIS, "So the population is about fifty million."),
                Step(4, StepKind.FINAL, "Ireland has about 50 million people."),
            ],
            "Ireland has about 50 million people.",
        ))
        truth[tid] = FailureLocus.SYNTHESIS

    # PLAN (inferable): no tool calls at all.
    for i in (1, 2):
        tid = f"attr_plan_{i}"
        trajs.append(_traj(
            tid,
            [
                Step(0, StepKind.FINAL, "The Eiffel Tower is in Berlin."),
            ],
            "The Eiffel Tower is in Berlin.",
        ))
        truth[tid] = FailureLocus.PLAN

    # TOOL_SELECTION (NOT observable from trace): wrong tool succeeds, answer wrong.
    for i in (1, 2):
        tid = f"attr_toolsel_{i}"
        trajs.append(_traj(
            tid,
            [
                Step(0, StepKind.PLAN, "Plan: get the stock price."),
                Step(1, StepKind.TOOL_CALL, "weather.get('2026-07-20')", tool_name="weather",
                     tool_args={"date": "2026-07-20"}),
                Step(2, StepKind.TOOL_RESULT, "Sunny, 24C.", tool_name="weather", tool_ok=True),
                Step(3, StepKind.SYNTHESIS, "Using the reading."),
                Step(4, StepKind.FINAL, "ACME stock is at 24."),
            ],
            "ACME stock is at 24.",
        ))
        # The trace CANNOT reveal this without a correct-tool oracle; the engine
        # will (honestly) land on synthesis/inferred rather than assert this.
        truth[tid] = FailureLocus.TOOL_SELECTION

    # UNKNOWABLE: opaque trace, no steps.
    for i in (1, 2):
        tid = f"attr_opaque_{i}"
        trajs.append(Trajectory(id=tid, task_id="attrib", model="agent_x", trial=0,
                                final_answer="42.", steps=()))
        truth[tid] = FailureLocus.SYNTHESIS  # author's private belief; trace can't show it

    return trajs, truth


# --------------------------------------------------------------------------- #
# Axis 3 — variance corpus (simulated from documented probabilities).
# --------------------------------------------------------------------------- #
# (task_id, p_alpha, p_beta)
VARIANCE_CELLS = [
    ("v_equal_50", 0.50, 0.50),   # identical
    ("v_small_gap", 0.55, 0.45),  # small gap, likely not distinguishable at this N
    ("v_large_gap", 0.90, 0.50),  # large gap, should be distinguishable
    ("v_equal_70", 0.70, 0.70),   # identical
    ("v_med_gap", 0.80, 0.60),    # medium gap
    ("v_equal_60", 0.60, 0.60),   # identical
]
K_TRIALS = 15


def _draw_model(rng, model: str, prob_of_cell, trajs, truth) -> None:
    for task_id, pa, pb in VARIANCE_CELLS:
        p = prob_of_cell(pa, pb)
        for trial in range(K_TRIALS):
            outcome = bool(rng.random() < p)
            tid = f"{task_id}__{model}__t{trial}"
            answer = "CORRECT (simulated)" if outcome else "WRONG (simulated)"
            trajs.append(Trajectory(
                id=tid, task_id=task_id, model=model, trial=trial,
                final_answer=answer, steps=(Step(0, StepKind.FINAL, answer),),
            ))
            truth[tid] = outcome


def build_variance_corpus() -> tuple[list[Trajectory], dict[str, bool]]:
    trajs: list[Trajectory] = []
    truth: dict[str, bool] = {}
    # alpha and beta share one RNG (interleaved per cell); gamma uses a separate
    # RNG and alpha's probabilities, so gamma is a genuine same-distribution twin
    # of alpha (expected verdict: NOT distinguishable) while alpha/beta stay stable.
    rng_ab = np.random.default_rng(4242)
    for task_id, pa, pb in VARIANCE_CELLS:
        for model, p in (("model_alpha", pa), ("model_beta", pb)):
            for trial in range(K_TRIALS):
                outcome = bool(rng_ab.random() < p)
                tid = f"{task_id}__{model}__t{trial}"
                answer = "CORRECT (simulated)" if outcome else "WRONG (simulated)"
                trajs.append(Trajectory(
                    id=tid, task_id=task_id, model=model, trial=trial,
                    final_answer=answer, steps=(Step(0, StepKind.FINAL, answer),),
                ))
                truth[tid] = outcome
    rng_g = np.random.default_rng(9999)
    _draw_model(rng_g, "model_gamma", lambda pa, pb: pa, trajs, truth)
    return trajs, truth


def main() -> None:
    d = data_dir()
    os.makedirs(os.path.join(d, "judge"), exist_ok=True)
    os.makedirs(os.path.join(d, "attribution"), exist_ok=True)
    os.makedirs(os.path.join(d, "variance"), exist_ok=True)
    os.makedirs(os.path.join(d, "judge_outputs"), exist_ok=True)

    tasks, trajs, gold = build_judge_corpus()
    save_tasks(tasks, os.path.join(d, "judge", "tasks.json"))
    save_trajectories(trajs, os.path.join(d, "judge", "trajectories.json"))
    save_gold(gold, os.path.join(d, "judge", "gold.json"))
    print(f"judge corpus: {len(tasks)} tasks, {len(trajs)} trajectories, {len(gold)} gold labels")

    a_trajs, a_truth = build_attribution_corpus()
    save_trajectories(a_trajs, os.path.join(d, "attribution", "trajectories.json"))
    save_attribution_truth(a_truth, os.path.join(d, "attribution", "truth.json"))
    print(f"attribution corpus: {len(a_trajs)} failing trajectories")

    v_trajs, v_truth = build_variance_corpus()
    save_trajectories(v_trajs, os.path.join(d, "variance", "trajectories.json"))
    save_variance_truth(v_truth, os.path.join(d, "variance", "truth.json"))
    print(f"variance corpus: {len(v_trajs)} trajectories over {len(VARIANCE_CELLS)} cells x {K_TRIALS} trials")


if __name__ == "__main__":
    main()

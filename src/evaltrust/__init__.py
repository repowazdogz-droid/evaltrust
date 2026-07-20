"""EvalTrust — a reliability benchmark for agent evaluation.

It measures where agent *evaluation* is fragile or misleading (unvalidated
judges, guessed failure attribution, hidden non-determinism), not agent
capability. Three axes, each a defensible number recomputable from stored traces:

* :mod:`evaltrust.axes.judge_reliability` — how well each judge agrees with human
  gold, and where it systematically fails.
* :mod:`evaltrust.axes.attribution` — where multi-step failures originate, graded
  Observed / Inferred / Unknowable.
* :mod:`evaltrust.axes.variance` — pass@k / pass^k distributions and whether a
  claimed model difference survives run-to-run variance.
"""

from __future__ import annotations

__version__ = "0.1.0"

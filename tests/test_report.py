from __future__ import annotations

from evaltrust.report import assemble, build_attribution_axis, render_markdown
from evaltrust.types import Step, StepKind, Trajectory


def _attrib_data():
    trajs = {
        "o1": Trajectory("o1", "a", "m", 0, "x", (
            Step(1, StepKind.TOOL_CALL, "c", tool_name="w"),
            Step(2, StepKind.TOOL_RESULT, "e", tool_name="w", tool_ok=False,
                 tool_error="invalid argument"),
        )),
        "u1": Trajectory("u1", "a", "m", 0, "x", ()),
    }
    return trajs, {"o1": True, "u1": True}


def test_assemble_has_digest_and_limitations():
    trajs, failed = _attrib_data()
    section = build_attribution_axis(trajs, failed)
    report = assemble({"attribution": section}, meta={"tool": "evaltrust"})
    assert "digest" in report and len(report["digest"]) == 64
    assert report["limitations"]
    # digest recomputes identically on a second assemble
    report2 = assemble({"attribution": section}, meta={"tool": "evaltrust"})
    assert report["digest"] == report2["digest"]


def test_every_rendered_claim_is_tagged():
    trajs, failed = _attrib_data()
    section = build_attribution_axis(trajs, failed)
    report = assemble({"attribution": section}, meta={"tool": "evaltrust"})
    md = render_markdown(report)
    # Each claim bullet must carry a bracketed epistemic tag.
    for line in md.splitlines():
        if line.startswith("- **["):
            assert any(tag in line for tag in ("[OBSERVATION]", "[INFERENCE]", "[UNKNOWN]"))
    assert "Limitations" in md

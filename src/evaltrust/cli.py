"""Console entry point for EvalTrust (``evaltrust``).

This is a thin wrapper over the existing, README-documented workflow. ``report``
and ``recompute`` run the very same scripts the README documents
(``scripts/build_report.py`` and ``scripts/recompute.py``), so the console
command and the ``python scripts/...`` invocations do byte-identical work. The
CLI adds **no** analysis logic and therefore cannot introduce claim drift; it
only makes the advertised ``evaltrust`` entry point resolve and dispatch.

Commands operate on an EvalTrust checkout (default: the current directory),
because the corpora under ``data/`` and the committed report under ``writeup/``
live in the repository, not in the installed package.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Callable

from evaltrust import __version__

Command = Callable[[argparse.Namespace], int]


def _script(root: str, name: str) -> str:
    path = os.path.join(root, "scripts", name)
    if not os.path.isfile(path):
        raise SystemExit(
            f"error: {os.path.join('scripts', name)} not found under --root {root!r}.\n"
            "Run this from an EvalTrust checkout, or pass --root pointing at one."
        )
    return path


def _run_script(root: str, name: str) -> int:
    # Same behaviour as `python scripts/<name>.py`; propagate its exit code.
    return subprocess.run([sys.executable, _script(root, name)]).returncode


def _cmd_recompute(args: argparse.Namespace) -> int:
    """Reproducibility contract: rebuild the report and assert the committed digest."""
    return _run_script(args.root, "recompute.py")


def _cmd_report(args: argparse.Namespace) -> int:
    """Assemble writeup/report.{json,md} from committed traces."""
    return _run_script(args.root, "build_report.py")


def _cmd_summary(args: argparse.Namespace) -> int:
    """Print the committed report's digest, axes present, and limitations.

    Reads only the committed writeup/report.json verbatim; needs no model access
    and performs no recomputation or reinterpretation.
    """
    path = os.path.join(args.root, "writeup", "report.json")
    if not os.path.isfile(path):
        print(
            f"error: {path} not found. Run `evaltrust report` first, or pass --root.",
            file=sys.stderr,
        )
        return 2
    with open(path, encoding="utf-8") as fh:
        report = json.load(fh)
    print(f"EvalTrust report  digest={report.get('digest')}")
    meta = report.get("meta") or {}
    if meta.get("note"):
        print(meta["note"])
    if meta.get("judges"):
        print(f"judges: {', '.join(meta['judges'])}")
    sections = report.get("sections") or {}
    if isinstance(sections, dict) and sections:
        print(f"\naxes reported: {', '.join(sorted(sections))}")
    limitations = report.get("limitations") or []
    if limitations:
        print("\nLimitations:")
        for item in limitations:
            print(f"  - {item}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaltrust",
        description="Reliability benchmark for agent evaluation. "
        "Wraps the documented analysis workflow over an EvalTrust checkout.",
    )
    parser.add_argument("--version", action="version", version=f"evaltrust {__version__}")
    sub = parser.add_subparsers(dest="command")

    def add(name: str, func: Command, help_text: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_text, description=func.__doc__)
        sp.add_argument(
            "--root",
            default=os.getcwd(),
            help="EvalTrust checkout root (default: current directory).",
        )
        sp.set_defaults(func=func)
        return sp

    add("recompute", _cmd_recompute, "Rebuild the report and assert the committed digest.")
    add("report", _cmd_report, "Assemble writeup/report.{json,md} from committed traces.")
    add("summary", _cmd_summary, "Print the committed report's digest, axes, and limitations.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

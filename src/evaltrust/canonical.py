"""Canonical, deterministic (de)serialization.

Every number this package reports must recompute *byte-identically* from stored
raw traces. That guarantee is only as strong as the serialization it rests on,
so all persisted JSON goes through here:

* keys are sorted,
* floats are rounded to a fixed number of decimals and emitted via a stable
  formatter (so 0.1+0.2 style drift never changes a committed digest),
* UTF-8 is preserved (no ``\\uXXXX`` escaping churn),
* a trailing newline is always written.

The rounding precision (:data:`FLOAT_DECIMALS`) is part of the reproducibility
contract: change it and digests change, on purpose.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

FLOAT_DECIMALS = 6


def _round_floats(obj: Any) -> Any:
    """Recursively round floats so serialization is insensitive to ULP drift."""
    if isinstance(obj, float):
        # Normalize -0.0 to 0.0 and NaN/inf to strings (they must never appear
        # in a committed number silently).
        if obj != obj:  # NaN
            return "NaN"
        if obj in (float("inf"), float("-inf")):
            return "Infinity" if obj > 0 else "-Infinity"
        r = round(obj, FLOAT_DECIMALS)
        return 0.0 if r == 0 else r
    if isinstance(obj, dict):
        return {k: _round_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_floats(v) for v in obj]
    return obj


def dumps(obj: Any) -> str:
    """Deterministic JSON string (sorted keys, rounded floats, trailing NL)."""
    return (
        json.dumps(
            _round_floats(obj),
            sort_keys=True,
            ensure_ascii=False,
            indent=2,
            separators=(",", ": "),
        )
        + "\n"
    )


def digest(obj: Any) -> str:
    """SHA-256 of the canonical serialization — the recompute fingerprint."""
    return hashlib.sha256(dumps(obj).encode("utf-8")).hexdigest()


def load(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def dump(obj: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(dumps(obj))

from __future__ import annotations

from evaltrust.canonical import digest, dumps


def test_sorted_keys_and_trailing_newline():
    s = dumps({"b": 1, "a": 2})
    assert s.index('"a"') < s.index('"b"')
    assert s.endswith("\n")


def test_float_rounding_is_stable():
    # 0.1 + 0.2 != 0.3 in float, but canonical rounding erases the drift.
    assert dumps(0.1 + 0.2) == dumps(0.3)


def test_digest_is_deterministic():
    obj = {"x": [3, 1, 2], "y": {"k": 0.1 + 0.2}}
    assert digest(obj) == digest({"y": {"k": 0.3}, "x": [3, 1, 2]})


def test_nan_and_inf_are_not_silent():
    assert '"NaN"' in dumps(float("nan"))
    assert '"Infinity"' in dumps(float("inf"))

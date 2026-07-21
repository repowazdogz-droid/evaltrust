"""Verdict parsing.

The single rule this module exists to enforce: a judge that did not commit to a
parseable verdict returns **None**, and the item is dropped. It is never coerced
to PASS or FAIL.

This matters more than it looks. Defaulting unparsed output to a fixed verdict
would make two broken judges agree perfectly while both scored badly against
truth -- which is pixel-for-pixel identical to the high-agreement/low-accuracy
finding E1 hunts for. Pre-registration §6.1 requires ruling that artifact out
before any witness is accepted, and that starts here.
"""

from __future__ import annotations

import re

_CORRECT = re.compile(r'"correct"\s*:\s*(true|false)', re.IGNORECASE)
_META = re.compile(r'"verdict_was_correct"\s*:\s*(true|false)', re.IGNORECASE)


def parse_verdict(raw: str) -> bool | None:
    """True / False, or None when the judge did not commit to a parseable verdict."""
    if not raw or not raw.strip():
        return None
    for pat in (_CORRECT, _META):
        m = pat.search(raw)
        if m:
            return m.group(1).lower() == "true"
    # A bare boolean counts only when the reply is essentially just that.
    s = raw.strip().strip("`").strip().lower().rstrip(".")
    if s in {"true", "false"}:
        return s == "true"
    return None

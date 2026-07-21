"""Unified multi-provider chat client for the agreement/accuracy experiments.

Standard library only, so a clean clone needs no extra install to *replay* the
committed data (regenerating it needs network + a local Ollama server).

Three commitments this module exists to keep:

1. **Exact parameters are recorded, not assumed.** Every call returns the
   parameters actually sent, including deviations forced by a provider (some
   reasoning models reject ``temperature=0``). The report reads these back; it
   never restates what we *intended* to send.
2. **A failure is a failure.** Network errors, refusals and unparseable output
   are recorded as such and are never silently coerced into a verdict. The
   pre-registration (§6.1) requires dropping unparsed items rather than
   defaulting them, because a default verdict manufactures agreement between two
   broken judges — which is indistinguishable by eye from the result we are
   hunting.
3. **Calls are cached on disk by content hash**, so an interrupted run resumes
   without re-billing, and so the committed cache *is* the published raw data.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

_SECRET_LOCK = threading.Lock()
_SECRETS: dict[str, str] = {}


def secret(name: str) -> str:
    """Fetch an API key from the environment, falling back to Doppler."""
    with _SECRET_LOCK:
        if name in _SECRETS:
            return _SECRETS[name]
        val = os.environ.get(name, "")
        if not val:
            try:
                val = subprocess.run(
                    ["doppler", "secrets", "get", name, "--plain",
                     "--project", "omega", "--config", "dev"],
                    capture_output=True, text=True, cwd=str(Path.home()), timeout=30,
                ).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                val = ""
        _SECRETS[name] = val
        return val


@dataclass
class Call:
    """One model call and everything needed to audit it."""

    model: str
    provider: str
    prompt: str
    text: str = ""                       # verbatim model output
    ok: bool = True
    error: str = ""
    params_sent: dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0
    attempts: int = 1

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# --------------------------------------------------------------------------- #
# Per-provider adapters. Each returns (text, params_actually_sent).
# --------------------------------------------------------------------------- #
def _anthropic(model: str, prompt: str, max_tokens: int, timeout: float) -> tuple[str, dict[str, Any]]:
    # Newer Anthropic models reject `temperature` outright ("`temperature` is
    # deprecated for this model"). We try temperature=0 first for comparability
    # with the rest of the roster, and fall back to omitting it. The params
    # ACTUALLY sent are returned either way, so the report states the deviation
    # rather than the intent.
    params: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "temperature": 0}
    hdrs = {"x-api-key": secret("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01"}
    url = "https://api.anthropic.com/v1/messages"
    msg = [{"role": "user", "content": prompt}]
    try:
        body = _post(url, {**params, "messages": msg}, hdrs, timeout)
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            raise
        detail = exc.read().decode("utf-8", "replace")
        if "temperature" not in detail:
            raise
        params = {"model": model, "max_tokens": max_tokens,
                  "temperature": "OMITTED (provider: deprecated for this model)"}
        body = _post(url, {"model": model, "max_tokens": max_tokens, "messages": msg},
                     hdrs, timeout)
    parts = [b.get("text", "") for b in body.get("content", []) if b.get("type") == "text"]
    return "".join(parts), params


def _openai(model: str, prompt: str, max_tokens: int, timeout: float) -> tuple[str, dict[str, Any]]:
    # gpt-5* are reasoning models: they use max_completion_tokens, force
    # temperature=1, and need a reasoning-effort setting. Recorded, not hidden.
    reasoning = model.startswith(("gpt-5", "o1", "o3", "o4"))
    if reasoning:
        params: dict[str, Any] = {
            "model": model,
            "max_completion_tokens": max(max_tokens, 2000),  # reasoning tokens count here
            "temperature": 1,   # provider-forced; deviation from the temp-0 protocol
            "reasoning_effort": "low",
        }
    else:
        params = {"model": model, "max_tokens": max_tokens, "temperature": 0}
    body = _post(
        "https://api.openai.com/v1/chat/completions",
        {**params, "messages": [{"role": "user", "content": prompt}]},
        {"Authorization": "Bearer " + secret("OPENAI_API_KEY")},
        timeout,
    )
    return body["choices"][0]["message"].get("content") or "", params


def _google(model: str, prompt: str, max_tokens: int, timeout: float) -> tuple[str, dict[str, Any]]:
    gen: dict[str, Any] = {"temperature": 0, "maxOutputTokens": max(max_tokens, 2000)}
    # Gemini 2.5+ "thinking" is on by default; disable where the knob exists so
    # the judge is doing the same job as the others. Recorded either way.
    if "2.5" in model or "-3" in model or "3." in model:
        gen["thinkingConfig"] = {"thinkingBudget": 0}
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
           f"?key={secret('GEMINI_API_KEY')}")
    payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen}
    try:
        body = _post(url, payload, {}, timeout)
    except urllib.error.HTTPError as exc:
        # gemini-2.5-pro cannot disable thinking ("This model only works in
        # thinking mode"). Retry with thinking left on and record that it was on,
        # so the roster's parameter table shows the real difference.
        if exc.code != 400 or "thinking" not in exc.read().decode("utf-8", "replace").lower():
            raise
        gen.pop("thinkingConfig", None)
        gen["thinking"] = "ON (provider: model only works in thinking mode)"
        body = _post(url, {"contents": [{"parts": [{"text": prompt}]}],
                           "generationConfig": {k: v for k, v in gen.items()
                                                if k != "thinking"}}, {}, timeout)
    cands = body.get("candidates", [])
    if not cands:
        raise RuntimeError(f"no candidates: {json.dumps(body)[:200]}")
    parts = cands[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts), {"model": model, **gen}


def _ollama(model: str, prompt: str, max_tokens: int, timeout: float) -> tuple[str, dict[str, Any]]:
    opts = {"temperature": 0, "seed": 0, "num_predict": max_tokens}
    payload: dict[str, Any] = {"model": model, "prompt": prompt, "stream": False, "options": opts}
    # qwen3 / deepseek-r1 emit <think> blocks by default; disable so the judge
    # answers in the same format as the rest of the roster.
    if model.startswith(("qwen3", "deepseek-r1")):
        payload["think"] = False
    body = _post(os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate"),
                 payload, {}, timeout)
    params: dict[str, Any] = {"model": model, **opts}
    # Only report a thinking setting for models that actually have one. Saying
    # "thinking=ON(default)" for gemma3 or hermes3 would invent a configuration
    # difference that does not exist and make the confound look worse than it is.
    if "think" in payload:
        params["think"] = payload["think"]
    else:
        params["think"] = "n/a (not a reasoning model)"
    return str(body.get("response", "")), params


_ADAPTERS = {"anthropic": _anthropic, "openai": _openai,
             "google": _google, "ollama": _ollama}

_RETRYABLE = ("429", "500", "502", "503", "504", "overloaded", "timed out",
              "timeout", "connection", "reset")


class Client:
    """Disk-cached, retrying, thread-safe model client."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _key(self, provider: str, model: str, prompt: str, tag: str) -> str:
        h = hashlib.sha256(f"{provider}\x00{model}\x00{tag}\x00{prompt}".encode()).hexdigest()
        return h[:40]

    def call(self, provider: str, model: str, prompt: str, *, tag: str = "",
             max_tokens: int = 300, timeout: float = 180.0, retries: int = 8) -> Call:
        key = self._key(provider, model, prompt, tag)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            try:
                cached = Call(**json.loads(path.read_text()))
                # Only successes are reusable. A cached FAILURE must be retried:
                # otherwise a transient 429 or a since-fixed parameter bug is
                # frozen into the dataset permanently, and the judge silently
                # stays broken across every later run.
                if cached.ok:
                    return cached
            except (json.JSONDecodeError, TypeError):
                pass  # corrupt cache entry: re-fetch

        adapter = _ADAPTERS[provider]
        started = time.time()
        last = ""
        for attempt in range(1, retries + 1):
            try:
                text, params = adapter(model, prompt, max_tokens, timeout)
                call = Call(model=model, provider=provider, prompt=prompt, text=text,
                            ok=True, params_sent=params,
                            latency_s=round(time.time() - started, 3), attempts=attempt)
                break
            except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
                last = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, urllib.error.HTTPError):
                    try:
                        last += " :: " + exc.read().decode("utf-8", "replace")[:300]
                    except Exception:  # noqa: BLE001
                        pass
                if attempt < retries and any(s in last.lower() for s in _RETRYABLE):
                    # 429s here are token-per-minute limits, so back off in
                    # minutes not seconds; 4 retries was not enough for gpt-4.1.
                    time.sleep(min(2 ** attempt, 90))
                    continue
                call = Call(model=model, provider=provider, prompt=prompt, ok=False,
                            error=last[:500], latency_s=round(time.time() - started, 3),
                            attempts=attempt)
                break

        with self._lock:
            path.write_text(json.dumps(call.to_json(), ensure_ascii=False))
        return call

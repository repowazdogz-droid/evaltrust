"""The judge and generator roster, with lineage metadata.

Two things are enforced here rather than trusted:

* **Generator/judge disjointness at model level** (pre-registration §4). No judge
  grades an answer it produced. The earlier N=45 work had 2 of 3 judge models
  also generating answers; :func:`assert_disjoint` makes a recurrence a test
  failure rather than a footnote.
* **The difference between a verifiable and an unverifiable lineage claim.**
  ``base`` is only populated where the base model is publicly documented (open
  weights). For closed API models it is ``None`` and only ``vendor`` is
  available. Analyses that need "shares a base model" must use ``base`` and will
  therefore silently cover *only* the open-weight judges — which is the honest
  scope, and is why the pre-registration runs the lineage analysis twice.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    name: str          # stable id used in data files
    provider: str      # anthropic | openai | google | ollama | deterministic
    api_model: str     # exact version string sent to the API
    vendor: str        # verifiable: who ships it
    base: str | None   # publicly documented base model, or None if unverifiable
    tier: str          # frontier_api | small_api | open_weight | deterministic
    # bona_fide = a scoring method someone would actually deploy, prompted in
    # good faith. control = an INSTRUMENT, deliberately mis-prompted or
    # otherwise not a real judge. This distinction has to be a field the code
    # reads, not a name convention a call site is trusted to remember: "all
    # judges" silently meant "everything in the roster" and leaked controls into
    # computations that must never see them.
    kind: str = "bona_fide"

    @property
    def lineage_verifiable(self) -> bool:
        return self.base is not None

    @property
    def is_control(self) -> bool:
        return self.kind == "control"


# --------------------------------------------------------------------------- #
# Judges: 20 -> 190 pairs. See pre-registration §4 and §7 for why 20 and not 6.
# --------------------------------------------------------------------------- #
JUDGES: tuple[Model, ...] = (
    # Anthropic — same vendor; base models not public, so base=None.
    Model("claude-opus-4-8",   "anthropic", "claude-opus-4-8",              "anthropic", None, "frontier_api"),
    Model("claude-sonnet-5",   "anthropic", "claude-sonnet-5",              "anthropic", None, "frontier_api"),
    Model("claude-sonnet-4-6", "anthropic", "claude-sonnet-4-6",            "anthropic", None, "frontier_api"),
    Model("claude-opus-4-5",   "anthropic", "claude-opus-4-5-20251101",     "anthropic", None, "frontier_api"),
    # OpenAI — same vendor; base models not public.
    Model("gpt-5",             "openai",    "gpt-5",                        "openai",    None, "frontier_api"),
    Model("gpt-5-mini",        "openai",    "gpt-5-mini",                   "openai",    None, "small_api"),
    Model("gpt-4.1",           "openai",    "gpt-4.1",                      "openai",    None, "frontier_api"),
    Model("gpt-4.1-mini",      "openai",    "gpt-4.1-mini",                 "openai",    None, "small_api"),
    Model("gpt-4.1-nano",      "openai",    "gpt-4.1-nano",                 "openai",    None, "small_api"),
    # Google — same vendor; base models not public.
    Model("gemini-2.5-pro",    "google",    "gemini-2.5-pro",               "google",    None, "frontier_api"),
    Model("gemini-2.5-flash",  "google",    "gemini-2.5-flash",             "google",    None, "small_api"),
    Model("gemini-3-flash",    "google",    "gemini-3-flash-preview",       "google",    None, "small_api"),
    # Open weight — base lineage is documented, so these are the ONLY judges for
    # which "shares a base model" is a checkable statement.
    Model("qwen3-14b",         "ollama",    "qwen3:14b",                    "alibaba",  "qwen3",    "open_weight"),
    Model("qwen3-32b",         "ollama",    "qwen3:32b",                    "alibaba",  "qwen3",    "open_weight"),
    Model("qwen2.5-coder-14b", "ollama",    "qwen2.5-coder:14b",            "alibaba",  "qwen2.5",  "open_weight"),
    # DeepSeek-R1 32B distill is a Qwen2.5-32B finetune -> Qwen2.5 lineage, NOT
    # a DeepSeek base. Coding by vendor here would be simply wrong.
    Model("deepseek-r1-32b",   "ollama",    "deepseek-r1:32b",              "deepseek", "qwen2.5",  "open_weight"),
    # Hermes 3 8B is a Llama-3.1-8B finetune.
    Model("hermes3-8b",        "ollama",    "hermes3:8b",                   "nousresearch", "llama3", "open_weight"),
    Model("gemma3-12b",        "ollama",    "gemma3:12b",                   "google",   "gemma3",   "open_weight"),
    # Deterministic — included because they span the LOW-accuracy end, which is
    # what keeps the analysis out of the band where §1's algebra dominates.
    Model("substring",         "deterministic", "substring-v1",             "n/a",      None, "deterministic"),
    Model("exec-oracle",       "deterministic", "exec-oracle-v1",           "n/a",      None, "deterministic"),
)

# --------------------------------------------------------------------------- #
# Generators: disjoint from JUDGES at model level. Deliberately mixed strength —
# weak generators are what supply natural wrong answers.
# --------------------------------------------------------------------------- #
GENERATORS: tuple[Model, ...] = (
    Model("gen-gpt-3.5-turbo", "openai",    "gpt-3.5-turbo",                "openai",    None, "small_api"),
    Model("gen-gpt-4o-mini",   "openai",    "gpt-4o-mini",                  "openai",    None, "small_api"),
    Model("gen-haiku-4-5",     "anthropic", "claude-haiku-4-5-20251001",    "anthropic", None, "small_api"),
    # gemini-2.0-flash-lite was retired mid-study (404: "no longer available");
    # swapped for the current small Gemini. Model-level disjointness from the
    # judge roster is preserved (judges use 2.5-flash / 2.5-pro / 3-flash).
    Model("gen-gemini-2.5-fl", "google",    "gemini-2.5-flash-lite",        "google",    None, "small_api"),
    Model("gen-mistral-small", "ollama",    "mistral-small3.1:latest",      "mistral",  "mistral-small3.1", "open_weight"),
    Model("gen-llama3",        "ollama",    "llama3:latest",                "meta",     "llama3",   "open_weight"),
)

# --------------------------------------------------------------------------- #
# Instrument controls. NOT judges. Deliberately mis-prompted (pre-registration
# §8.4), inadmissible as E1-P1 evidence, and GSM8K-only because the mis-prompt
# rule is arithmetic-specific. They are first-class Models rather than ad-hoc
# tuples in a script so that every call site can ask what they are.
# --------------------------------------------------------------------------- #
CONTROLS: tuple[Model, ...] = (
    Model("adv-ctrl-openai", "openai", "gpt-4.1-mini", "openai", None, "small_api",
          kind="control"),
    Model("adv-ctrl-google", "google", "gemini-2.5-flash", "google", None, "small_api",
          kind="control"),
)

ALL_SCORERS: tuple[Model, ...] = JUDGES + CONTROLS
LLM_JUDGES = tuple(j for j in JUDGES if j.provider != "deterministic")
BY_NAME = {m.name: m for m in ALL_SCORERS + GENERATORS}

#: Names, by kind. Analyses must select from these rather than from "everything".
BONA_FIDE_NAMES: frozenset[str] = frozenset(m.name for m in ALL_SCORERS if not m.is_control)
CONTROL_NAMES: frozenset[str] = frozenset(m.name for m in ALL_SCORERS if m.is_control)


def is_control(name: str) -> bool:
    """True if ``name`` is an instrument control rather than a bona fide judge.

    Unknown names are treated as controls (fail closed): an unrecognised scorer
    is more safely excluded from a bona-fide-only computation than silently
    admitted to one.
    """
    m = BY_NAME.get(name)
    return True if m is None else m.is_control


def bona_fide(names):
    """Filter any iterable of judge names down to bona fide judges."""
    return [n for n in names if not is_control(n)]


def assert_disjoint() -> None:
    """Enforce the pre-registered contamination constraint. Raises on violation."""
    j_api = {j.api_model for j in JUDGES}
    g_api = {g.api_model for g in GENERATORS}
    overlap = j_api & g_api
    if overlap:
        raise AssertionError(
            f"CONTAMINATION: model(s) used as both generator and judge: {sorted(overlap)}"
        )
    j_names = [j.name for j in JUDGES]
    if len(set(j_names)) != len(j_names):
        raise AssertionError("duplicate judge names")


def same_vendor(a: Model, b: Model) -> bool:
    return a.vendor == b.vendor and a.vendor != "n/a"


def same_base(a: Model, b: Model) -> bool | None:
    """True/False if both lineages are verifiable, else None (unknowable).

    Returning None rather than False is the point: for two Anthropic models we do
    not know whether they share a base, and recording that as "different base"
    would silently convert an unknown into a negative observation.
    """
    if a.base is None or b.base is None:
        return None
    return a.base == b.base


def pairs() -> list[tuple[Model, Model]]:
    out = []
    for i, a in enumerate(JUDGES):
        for b in JUDGES[i + 1:]:
            out.append((a, b))
    return out


assert_disjoint()

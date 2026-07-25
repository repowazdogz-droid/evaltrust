"""Fetch and commit the item sets with their objective ground truth."""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from evaltrust.agreement.items import fetch_gsm8k, fetch_mbpp  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "agreement")
N_GSM8K, N_MBPP = 400, 200

def main() -> None:
    g, g_ex = fetch_gsm8k(N_GSM8K)
    print(f"gsm8k: {len(g)} items, {g_ex} excluded (unparseable key)")
    m, m_ex = fetch_mbpp(N_MBPP)
    print(f"mbpp:  {len(m)} items, {m_ex} excluded (no tests / reference fails own tests)")
    items = [i.to_json() for i in g + m]
    with open(os.path.join(OUT, "items.json"), "w") as fh:
        json.dump(items, fh, indent=1, sort_keys=True)
    with open(os.path.join(OUT, "items_meta.json"), "w") as fh:
        json.dump({"n_gsm8k": len(g), "n_mbpp": len(m),
                   "excluded_gsm8k": g_ex, "excluded_mbpp": m_ex,
                   "gsm8k_source": "openai/grade-school-math test.jsonl (arXiv 2110.14168)",
                   "mbpp_source": "google-research/mbpp mbpp.jsonl (arXiv 2108.07732)"},
                  fh, indent=1, sort_keys=True)
    print(f"total {len(items)} items -> data/agreement/items.json")

if __name__ == "__main__":
    main()

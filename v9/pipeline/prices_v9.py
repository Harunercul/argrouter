"""v9 prices: RouterArena's published pricing rule (scripts/pricing/sync_openrouter.py, model_price) applied to the
OpenRouter endpoints of today: the lab's own standard-tier price, else the median over standard-tier hosts that
are not below 8-bit. The plain list price of /api/v1/models can be a cheap host's price (deepseek-v4.1-flash-1017
lists $0.02/$0.20, DeepSeek's own price is $0.15/$0.60), which is not what the evaluator bills.

    python bench/v9/prices_v9.py   -> route_data/v9/prices_rule_<date>.json
"""

from __future__ import annotations

import datetime
import json
import statistics
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from load_v9 import CANDS, V9  # noqa: E402

FIRST_PARTY = {"anthropic": {"Anthropic"}, "deepseek": {"DeepSeek"}, "google": {"Google", "Google AI Studio"},
               "openai": {"OpenAI"}, "xiaomi": {"Xiaomi"}, "z-ai": {"Z.AI"}, "qwen": {"Alibaba"}}
LOW_BIT = {"fp4", "mxfp4", "nvfp4", "int4"}
EXTRA = ["google/gemini-embedding-2"]


def price(mid: str):
    if "embedding" in mid:  # embeddings have no endpoints listing: the list price (Google's own)
        d = {m["id"]: m for m in httpx.get("https://openrouter.ai/api/v1/embeddings/models", timeout=30).json()["data"]}
        return [round(float(d[mid]["pricing"]["prompt"]) * 1e6, 6), 0.0], "list price"
    url = f"https://openrouter.ai/api/v1/models/{mid}/endpoints"
    eps = httpx.get(url, timeout=30).json()["data"]["endpoints"]
    std = [e for e in eps if e.get("service_tier") in (None, "standard") and e["pricing"].get("prompt") is not None]
    std = [e for e in std if (e.get("status") or 0) >= 0] or std
    pr = lambda e: (round(float(e["pricing"]["prompt"]) * 1e6, 6), round(float(e["pricing"].get("completion") or 0) * 1e6, 6))
    own = [e for e in std if e["provider_name"] in FIRST_PARTY.get(mid.split("/")[0], set())]
    if own:
        best = min(own, key=lambda e: sum(pr(e)))
        return list(pr(best)), f"{best['provider_name']} (lab's own)"
    hosts = [e for e in std if str(e.get("quantization")) not in LOW_BIT] or std
    ps = [pr(e) for e in hosts]
    return [statistics.median(p[0] for p in ps), statistics.median(p[1] for p in ps)], f"median of {len(ps)} hosts"


if __name__ == "__main__":
    out = {}
    for m in sorted({c.split("@")[0] for c in CANDS} | set(EXTRA)):
        p, basis = price(m)
        out[m] = p
        print(f"{m:36} {p[0]:7.3f} {p[1]:7.3f}  {basis}")
    day = datetime.date.today().isoformat()
    (V9 / f"prices_rule_{day}.json").write_text(json.dumps({"as_of": day, "rule": "lab's own standard-tier price, "
                                                            "else median over standard hosts (not <8-bit)",
                                                            "prices": out}, indent=1))

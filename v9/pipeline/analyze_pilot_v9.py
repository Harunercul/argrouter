"""v9 pilot: terse rendering T (route_data/v9/pilot) vs rendering A (earlier labels) on the same 378 pilot items.

Equal benchmark shares (no RouterArena shares), grader grade_v4, cost = tokens x OpenRouter list price of 2026-12-04
(route_data/v9/prices_or_2026-12-04.json; an effort variant is priced as its base model).

    python bench/v9/analyze_pilot_v9.py
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v7"))
import fit_router_v7 as f  # noqa: E402

if __name__ == "__main__":
    prices = json.loads((f.ROOT / "route_data/v9/prices_or_2026-12-04.json").read_text())["prices"]
    pilot = f.jsonl(f.ROOT / "route_data/v7/variant_pilot.jsonl")
    ids = {it["id"]: it for it in pilot}
    bc = collections.Counter(it["benchmark"] for it in pilot)
    we = {i: 1 / len(bc) / bc[it["benchmark"]] for i, it in ids.items()}

    def load(folders):
        res = collections.defaultdict(dict)
        for folder in folders:
            for p in sorted(folder.glob("*.jsonl")):
                for r in f.jsonl(p):
                    if r.get("error") or r["gidx"] not in ids:
                        continue
                    pr = prices.get(r["model"].split("@")[0])
                    if pr is None:  # no longer listed on OpenRouter
                        continue
                    cost = ((r.get("input_tokens") or 0) * pr[0] + (r.get("output_tokens") or 0) * pr[1]) / 1e6
                    res[r["model"]][r["gidx"]] = (f.grade(ids[r["gidx"]], r.get("response") or ""), cost,
                                                  r.get("output_tokens") or 0)
        return res

    T = load([f.ROOT / "route_data/v9/pilot"])
    A = load(f.FOLDERS + [f.ROOT / "route_data/v7/variant_pilot"])

    def summary(d):
        ks = list(d)
        ws = np.array([we[k] for k in ks])
        ws /= ws.sum()
        acc = ws @ np.array([d[k][0] for k in ks])
        cost = ws @ np.array([d[k][1] for k in ks]) * 1000
        return acc, cost, f.arena(acc, cost), np.median([d[k][2] for k in ks]), len(ks)

    print(f"{'model':38} {'n':>4} {'T acc':>6} {'T $/1K':>7} {'T arena':>7} {'T out':>6} | "
          f"{'A acc':>6} {'A $/1K':>7} {'A arena':>7} {'A out':>6}")
    rows = []
    for m, d in T.items():
        if len(d) < 0.95 * len(ids):
            print(f"{m:38} only {len(d)} rows")
            continue
        a = A.get(m) or A.get(m.replace("-1017", "")) or {}
        common = [k for k in d if k in a]
        ta = summary(d)
        aa = summary({k: a[k] for k in common}) if len(common) > 0.9 * len(ids) else None
        rows.append((m, ta, aa))
    for m, ta, aa in sorted(rows, key=lambda r: -r[1][2]):
        s = f"{m:38} {ta[4]:4} {ta[0] * 100:5.1f}% {ta[1]:7.3f} {ta[2]:7.2f} {ta[3]:6.0f} | "
        s += f"{aa[0] * 100:5.1f}% {aa[1]:7.3f} {aa[2]:7.2f} {aa[3]:6.0f}" if aa else "   (no A labels)"
        print(s)

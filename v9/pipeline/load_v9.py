"""v9 labels: for each candidate, the mean of its rendering-A and rendering-T labels (correctness and cost) per item.

A labels: the v4/v5/v7 matrices (+ route_data/v9/matrix_A for models new in v9); T labels: route_data/v9/matrix_T.
Code items use the same prompt under A and T, so their T label is the A label (LCB graded in the sandbox).
Cost = tokens x price by RouterArena's published rule (prices_v9.py); an effort variant is priced as its base model.
The 8 v4 reference models (A labels) are only used for the difficulty weights. No RouterArena data.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v7"))
import compare_emb as ce  # noqa: E402
import fit_router_v7 as f  # noqa: E402

V9 = f.ROOT / "route_data" / "v9"
PRICES = {**json.loads((V9 / "prices_or_2026-12-04.json").read_text())["prices"],  # reference models only
          **json.loads((V9 / "prices_rule_2026-12-04.json").read_text())["prices"]}  # candidates: prices_v9.py
CANDS = ["tencent/hy4-flash", "google/gemini-3.7-flash@low", "google/gemini-3.7-flash@minimal",
         "deepseek/deepseek-v4.1-flash-1017", "openai/gpt-6.1-terra@low", "openai/gpt-6-luna",
         "xiaomi/mimo-v2.6-flash", "anthropic/claude-haiku-5.5", "google/gemini-3.8-flash"]
OBJECTIVE = "hard@0.25"  # equal benchmark shares x (0.25 + reference error), noise items 0; cost x 1.0


def _labels(folders, items, idx, lcb, models):
    s = {m: np.full(len(items), np.nan) for m in models}
    c = {m: np.full(len(items), np.nan) for m in models}
    for folder in folders:
        for m in models:
            p = folder / (m.replace("/", "__") + ".jsonl")
            if not p.exists():
                continue
            pr = PRICES[m.split("@")[0]]
            for r in f.jsonl(p):
                if r.get("error") or r["gidx"] not in idx:
                    continue
                i = idx[r["gidx"]]
                it = items[i]
                g = lcb.get(m, {}).get(it["id"]) if it["task"] == "code" else f.grade(it, r.get("response") or "")
                if g is not None:
                    s[m][i] = g
                c[m][i] = ((r.get("input_tokens") or 0) * pr[0] + (r.get("output_tokens") or 0) * pr[1]) / 1e6
    return s, c


def load_v9():
    """-> items, CANDS, S (mean of A and T), C (mean of A and T), w (objective weights), parts {A/T: (S, C)}."""
    items, models, S_all, _, ref, _ = f.load_v7(PRICES)
    assert ref.sum() == 8 and not np.isnan(S_all[ref]).any()
    idx = {it["id"]: i for i, it in enumerate(items)}
    lcb = collections.defaultdict(dict)
    for p in f.LCB + [V9 / "lcb_graded.jsonl"]:
        if p.exists():
            for r in f.jsonl(p):
                lcb[r["model"]][r.get("id") or r["gidx"]] = float(r["score"])
    sA, cA = _labels(f.FOLDERS + [V9 / "matrix_A"], items, idx, lcb, CANDS)
    sT, cT = _labels([V9 / "matrix_T"], items, idx, lcb, CANDS)
    code = np.array([it["task"] == "code" for it in items])
    for m in CANDS:
        sT[m][code], cT[m][code] = sA[m][code], cA[m][code]
    SA, CA = np.array([sA[m] for m in CANDS]), np.array([cA[m] for m in CANDS])
    ST, CT = np.array([sT[m] for m in CANDS]), np.array([cT[m] for m in CANDS])
    for name, X in (("A correctness", SA), ("A cost", CA), ("T correctness", ST), ("T cost", CT)):
        miss = np.isnan(X).sum(1)
        assert not miss.any(), f"{name} missing: " + ", ".join(f"{m} {k}" for m, k in zip(CANDS, miss) if k)
    S, C = (SA + ST) / 2, (CA + CT) / 2
    # objective weights: reference difficulty from the 8 v4 models; noise = no candidate right under A or T
    Sref = np.vstack([S_all[ref], S])
    w = ce.weights(OBJECTIVE, items, Sref, np.arange(len(Sref)) < ref.sum(), list(range(ref.sum(), len(Sref))))
    return items, CANDS, S, C, w, {"A": (SA, CA), "T": (ST, CT)}

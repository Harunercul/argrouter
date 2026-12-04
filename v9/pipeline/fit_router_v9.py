"""Fit and freeze the argrouter v9 cluster router on OUR calibration set only (PLAN.md).

Labels: mean of rendering-A and terse rendering-T labels (load_v9). Objective: equal benchmark shares x (0.25 +
reference error), noise items 0, cost x 1.0, prices by the evaluator's published rule. Pool = consensus of the 10
nested half-split selections and lam for it on all items (select_v9.log). Router: k-means (k=30) on L2-normalised
gemini-embedding-2 embeddings of the three renderings of every item; per cluster and pool model, weighted mean
correctness and cost ($/1K), each shrunk to the model's overall mean with pseudo-count 5; a query goes to its
nearest centroid and then to argmax P - lam * K. Same class as v7 (route_cluster.py reads this file unchanged).

    python bench/v9/fit_router_v9.py --out route_data/v9/router_v9.npz
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v7"))
import compare_emb as ce  # noqa: E402
import fit_router_v7 as f  # noqa: E402
import load_v9  # noqa: E402

POOL = ["tencent/hy4-flash", "google/gemini-3.7-flash@low", "deepseek/deepseek-v4.1-flash-1017",
        "anthropic/claude-haiku-5.5", "google/gemini-3.7-flash@minimal"]
EMB = "google/gemini-embedding-2"
LAM, K, PSEUDO = 0.08, 30, 5.0

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=load_v9.V9 / "router_v9.npz")
    a = ap.parse_args()
    from sklearn.cluster import KMeans
    items, models, S, C, w, _ = load_v9.load_v9()
    pool = [models.index(m) for m in POOL]
    E = ce.load_emb(EMB.replace("/", "__"))
    X = np.vstack([E[r] for r in f.RENDER])
    ww = np.tile(w, len(f.RENDER))
    ww = ww / ww.mean()
    km = KMeans(n_clusters=K, n_init=3, random_state=0).fit(X)
    lab = km.labels_
    sw = np.bincount(lab, ww, K) + PSEUDO
    P, Kc = np.zeros((len(pool), K)), np.zeros((len(pool), K))
    for i, j in enumerate(pool):
        y, c = np.tile(S[j], len(f.RENDER)), np.tile(C[j] * 1000, len(f.RENDER))
        P[i] = (np.bincount(lab, ww * y, K) + PSEUDO * np.average(y, weights=ww)) / sw
        Kc[i] = (np.bincount(lab, ww * c, K) + PSEUDO * np.average(c, weights=ww)) / sw
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, pool=np.array(POOL), lam=LAM, emb_model=EMB, max_chars=f.MAX_CHARS,
             centroids=km.cluster_centers_.astype(np.float32), p=P, k=Kc)
    pick = np.array(POOL)[(P - LAM * Kc).argmax(0)]
    sizes = np.bincount(lab, minlength=K) // len(f.RENDER)
    print(f"pool {POOL}\nlam {LAM}, k {K}, pseudo {PSEUDO}, embedding {EMB}, objective {load_v9.OBJECTIVE}")
    for c in np.argsort(-sizes):
        top = collections.Counter(items[i]["benchmark"] for i in np.where(lab[: len(items)] == c)[0])
        print(f"  cluster {c:2} n={sizes[c]:4} -> {pick[c]:34} " + " ".join(f"{b}:{v}" for b, v in top.most_common(3)))
    share = collections.Counter(pick[lab[: len(items)]])
    print("clusters per model:", {m: int((pick == m).sum()) for m in POOL})
    print("our items per model:", {m: f"{share[m] / len(items) * 100:.0f}%" for m in POOL})
    print(f"saved {a.out}  sha256 {hashlib.sha256(a.out.read_bytes()).hexdigest()}")

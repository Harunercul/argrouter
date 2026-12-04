"""v9 pool and lambda (PLAN.md step 4): cluster router (k=30, pseudo 5, gemini-embedding-2), out-of-fold predictions
(leave-one-wrapper-out x 5 folds x seeds 0, 1); for split seeds 1-5, greedy selection + lambda on one half
(benchmark-stratified), scored on the other half, both ways. Pool = models picked in >= half of the 10 selections;
lambda chosen for that pool on all items. Objective: load_v9.OBJECTIVE, cost x 1.0.

    python bench/v9/select_v9.py
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v7"))
import compare_emb as ce  # noqa: E402
import load_v9  # noqa: E402
import select_cluster as sc  # noqa: E402
from nested_select import greedy  # noqa: E402

EMB = "google__gemini-embedding-2"
SPLIT_SEEDS = (1, 2, 3, 4, 5)

if __name__ == "__main__":
    sc.COST_SCALE = 1.0
    items, models, S, C, w, parts = load_v9.load_v9()
    cands = list(range(len(models)))
    ar = np.arange(len(items))
    print(f"{len(items)} items, {len(models)} candidates, {(w == 0).sum()} noise items (weight 0), "
          f"effective n {1 / (w @ w):.0f}\n\nsingle models (objective; A / T / mean labels):")
    for j in sorted(cands, key=lambda j: -sc.f.arena(w @ S[j], w @ C[j] * 1000)):
        cells = []
        for Sx, Cx in (parts["A"], parts["T"], (S, C)):
            acc, cost = w @ Sx[j], w @ Cx[j] * 1000
            cells.append(f"{acc * 100:5.1f}% ${cost:5.3f} {sc.f.arena(acc, cost):6.2f}")
        print(f"  {models[j]:36} " + " | ".join(cells))
    R = sc.oof_cluster(ce.load_emb(EMB), S, C, w, 30, 5.0)
    best1 = max(cands, key=lambda j: max(v[0] for v in sc.score([j], R, S, C, w).values()))
    picked, gains = collections.Counter(), []
    for seed in SPLIT_SEEDS:
        rng = np.random.default_rng(seed)
        half = np.zeros(len(items), int)
        for b in sorted({it["benchmark"] for it in items}):
            idx = rng.permutation([i for i, it in enumerate(items) if it["benchmark"] == b])
            half[idx[: len(idx) // 2]] = 1
        for h in (0, 1):
            ws, we = w * (half == h), w * (half != h)
            ws, we = ws / ws.sum(), we / we.sum()
            pool, lam = greedy(R, S, C, ws, cands)
            b1 = max(cands, key=lambda j: max(v[0] for v in sc.score([j], R, S, C, ws).values()))
            lam1 = max(sc.score([b1], R, S, C, ws).items(), key=lambda x: x[1][0])[0]
            s1, s0 = sc.score(pool, R, S, C, we)[lam], sc.score([b1], R, S, C, we)[lam1]
            picked.update(pool)
            gains.append(s1[0] - s0[0])
            print(f"seed {seed} half {h}: {[models[j].split('/')[-1] for j in pool]} lam {lam} | other half "
                  f"{s1[0]:.2f} (acc {s1[1] * 100:.1f}% ${s1[2]:.3f}/1K) vs best single "
                  f"{models[b1].split('/')[-1]} {s0[0]:.2f}  gain {s1[0] - s0[0]:+.2f}", flush=True)
    print(f"\nheld-out gain over the best single model: mean {np.mean(gains):+.2f}, sd {np.std(gains, ddof=1):.2f}")
    print("selection counts:", {models[j]: c for j, c in picked.most_common()})
    pool = [j for j, c in picked.items() if c >= len(SPLIT_SEEDS)]
    for name, pl in (("consensus", pool), ("best single", [best1])):
        res = sc.score(pl, R, S, C, w)
        lam = max(res, key=lambda x: res[x][0])
        print(f"{name:11} {[models[j] for j in pl]}\n            " +
              " ".join(f"{x}:{res[x][0]:.2f}" for x in sc.LAMS) +
              f"   best lam {lam}: {res[lam][0]:.2f} acc {res[lam][1] * 100:.1f}% ${res[lam][2]:.3f}/1K", flush=True)

# argrouter pre-registration, part 10: the v7 result, and the frozen v9 router

Date: 2026-12-04. Committed before the v9 router routes any RouterArena query. Part 9 is commit ec796ad.

## 1. The v7 result (run once on 2026-11-04, not submitted)
The part-9 router (6-model pool led by gemini-4-argon) ran once on RouterArena `main` 44cc1ff:

| metric | value |
|---|---:|
| Arena score | 76.99 |
| Accuracy | 83.07 % |
| Cost / 1K queries | $1.70 (answers $1.65 + embedding calls $0.05) |
| Robustness | 94.05 |

68 % of the queries went to gemini-4-argon, more than on our set. One query (MMLUPro_health_4857) was refused by
Gemini on every attempt and is scored 0.

**Why it was not submitted.**
1. Part 9 tuned the objective to two RouterArena totals (floor 0.25, cost x 0.6). That is tuning on RouterArena
   results, and the README forbids it.
2. RouterArena now prices every router at OpenRouter's prices as charged (#278, #283): the lab's own standard-tier
   price, else the median over hosts. Our profile priced gemini-4-argon at $2 / $10, which is Google's *flex* tier;
   its standard price is $4 / $20. Re-priced with the official `reprice.py`, v7 scores
   **75.43** ($2.96 / 1K).

v7 also showed why our cost estimates were off. Under our rendering A ("you may reason briefly first"), cheap
models write about twice as many output tokens as on RouterArena. For example, gemini-3.7-flash wrote a median of
297 output tokens on our set against 142 on RouterArena. This came from v7's own prediction file. It is the one
RouterArena-derived observation that shaped v9, and only in the general direction described in section 2. No
RouterArena number was matched.

## 2. v9: what changed, and what was NOT used
The lab log of v9, with timestamps, is [`PLAN_v9_lab_log.md`](PLAN_v9_lab_log.md): the plan, then two amendments.
Each amendment was written before the step it governs.

- **Labels from two prompt styles.** We wrote a terse rendering T of our own ([`pipeline/prompts_v9.py`](pipeline/prompts_v9.py)).
  It asks for the "Answer:" line only, with no working. Code prompts are unchanged. Each item's label is the mean of
  its A label and its T label, for both correctness and cost. We cannot know how a deployment phrases its prompts,
  and the two styles move cost and accuracy in opposite directions:
  - Under T, Gemini Flash costs half as much at the same accuracy.
  - Under T, models that answer without reasoning lose about 10 points.

  See [`pilot_v9.log`](pilot_v9.log).
- **Objective, fixed, not calibrated:** equal benchmark shares x (0.25 + mean error of the 8 fixed v4 reference
  models). Items no candidate answers get weight 0. Cost x 1.0. The 0.25 is the floor from the original part-4
  text, written before any clean-room router ran on RouterArena.
- **Not used in v9:**
  - the part-9 calibration (cost x 0.6), or any RouterArena total;
  - RouterArena composition counts (`ra_mix.json`);
  - per-benchmark RouterArena results;
  - RouterArena query texts.
- **Prices.** OpenRouter endpoints of 2026-12-04, priced with RouterArena's published pricing rule (the lab's own
  standard-tier price, else the median over hosts; [`pipeline/prices_v9.py`](pipeline/prices_v9.py),
  [`prices_rule_2026-12-04.json`](prices_rule_2026-12-04.json)).
  - **Amendment 2.** The first selection run priced candidates at the `/models` list price. For
    deepseek-v4.1-flash-1017 that is the cheapest of 52 hosts ($0.02 / $0.20), not DeepSeek's own price
    ($0.15 / $0.60). That run is kept as [`select_v9.listprice.log`](select_v9.listprice.log). Selection was re-run
    once with the rule prices.
  - **gemini-3.8-flash** is priced at its standard $1.50 / $7.50, not the promotion that ends 2026-12-31.

## 3. Candidates, labels, selection
- **Pilot:** 378 items, 16 cheap models, T only, $5.94. Kept: every model within 3 points of the best pilot score,
  all with at least 2 OpenRouter providers:
  - tencent/hy4-flash
  - gemini-3.7-flash@low
  - gemini-3.7-flash@minimal
  - deepseek-v4.1-flash-1017
  - gpt-6.1-terra@low
  - gpt-6-luna
  - mimo-v2.6-flash
  - claude-haiku-5.5
  - gemini-3.8-flash
- **Full labels:**
  - T labels on all 4,264 non-code items for the 9 models: $26.46.
  - A labels for hy4-flash, the one model new in v9: $2.46.
  - hy4-flash LiveCodeBench, graded in the network-less sandbox: 190 / 200
    ([`lcb_graded_v9.jsonl`](lcb_graded_v9.jsonl)).
- **Selection** ([`select_v9.log`](select_v9.log)):
  - Method: cluster router (k = 30, pseudo-count 5, gemini-embedding-2), out-of-fold, leave-one-wrapper-out.
    Five benchmark-stratified half-splits; greedy forward selection and λ on one half, scored on the other, both
    ways round.
  - **Held-out gain over the best single model: +1.40 on average** (sd 0.27; positive in 10 of 10 runs).
  - Pool: the models picked in at least half of the 10 selections. λ chosen for that pool on all items.

## 4. The frozen router
- **Pool:**
  - tencent/hy4-flash
  - google/gemini-3.7-flash@low
  - deepseek/deepseek-v4.1-flash-1017
  - anthropic/claude-haiku-5.5
  - google/gemini-3.7-flash@minimal
- **λ = 0.08**, k = 30, pseudo-count 5, embedding google/gemini-embedding-2.
- **Same router class as v7.** RouterArena runs the v7 scripts unchanged.
- **On our set** (objective above): 79.43, accuracy 83.6 %, $0.68 / 1K. Best single model, hy4-flash: 77.92.
  These numbers are not calibrated to RouterArena, so we state **no expected RouterArena score**.

| file | sha256 |
|---|---|
| router_v9.npz | `2a392c41cebec689f9d93e2a8b4b514c04c58d87f5411c4faf0a7798e9f727b5` |
| ../v7/pipeline/route_cluster.py (unchanged since part 9) | `8498e0536c63d2aa85d61d8ddf98d3aecca979544c9e10ef9f951b48e1927490` |
| ../v7/pipeline/ra_predict_cluster.py (unchanged since part 9) | `cef569289e221a66a3c71b9b519006ae83420e4cb4cd2fa6cb5ef37f4f2716dc` |
| pipeline/fit_router_v9.py | `c96f1eddabae16e9ec8dc6942bea88df93869cf2d8dd12aef425030ccb52f620` |
| pipeline/load_v9.py | `0ee2a818f038011a9d45a621e2e91119e07e3733e0d21ee62dc0f1b2d8b6a0f9` |
| fit_router_v9.log | `961e232dfdf3769a0ead35d473173d307c2063b2bb0eb12a8e2018323e812d15` |

## 5. The RouterArena run (after this commit, once)
- **Base:** RouterArena current `main`.
- **Price profiles** added at the published rule's prices:
  - tencent/hy4-flash ($0.07 / $0.281, median of 4 hosts);
  - deepseek/deepseek-v4.1-flash-1017 ($0.15 / $0.60, DeepSeek's own);
  - google/gemini-embedding-2 ($0.20 / $0, router calls only);
  - the aliases gemini-3.7-flash@low and @minimal.
- **Billing:** every query's embedding call goes into `router_usage`. Every answer is a fresh call. Failed calls are
  retried with the same model, and no routing decision changes after this commit.
- **Reporting:** the result goes into the submission whatever it is. The submission lists every RouterArena run of
  this project (v1, v2, #220, v4, v5 unscored, v6, v7, v9) and every piece of RouterArena information used.

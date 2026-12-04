# v9 plan (written 2026-12-04, before any v9 label was graded)

Goal: a clean resubmission. Nothing about v9 is tuned on RouterArena results.

## What changes from v7
- **Labels from a terse rendering T** (`prompts_v9.py`, ours): same task types and "Answer:" line as rendering A,
  but the model is told to reply with the answer line only. Code tasks unchanged. Reason: under A, cheap models
  write about 2x the output tokens, so A labels over-state cost (found in Nov 2026 from our own v7 RA run's token
  counts; this is disclosed).
- **Prices:** OpenRouter list prices of 2026-12-04 (`route_data/v9/prices_or_2026-12-04.json`), the default
  endpoint price, never a flex / batch / promotional tier we would not be billed at.
- **Objective (fixed now, not calibrated):** equal benchmark shares x (0.25 + mean error of the 8 v4 reference
  models), items no candidate answers get weight 0, cost x 1.0, arena score. 0.25 is the floor of the original
  part-4 text, written before any clean-room router ran on RouterArena. The v7 calibration to RouterArena totals
  (floor 0.25, cost x 0.6) is NOT used: no cost factor, and no RouterArena number enters any v9 decision.
- **No RouterArena composition counts** (`ra_mix.json`) in any v9 decision.

## Fixed procedure
1. Pilot (378 items, 18 per benchmark, no LCB): which cheap candidates get full T labels. Rule: keep a model if it
   is within 3 points of the best pilot arena score under the objective, or is the cheapest model within 6 points.
   At least 2 OpenRouter providers (part-6 rule).
2. Full T labels on all 4,464 items for the kept models; LCB graded in the sandbox (code prompts unchanged, so
   existing LCB grades are reused where the model was already graded).
3. Router class: the v7 cluster router (k-means k = 30, pseudo-count 5, embedding google/gemini-embedding-2,
   embedding call billed in router_usage).
4. Pool and lambda: nested half-split greedy selection as in part 9 (5 splits x 2 directions); models picked in at
   least half the selections form the pool; lambda from the grid on all items.
5. Freeze: hashes committed publicly, then one RouterArena run. Result reported whatever it is.

## Pilot result (2026-12-04, `analyze_pilot_v9.py`, equal benchmark shares, $5.94)
T halves the output of the Gemini Flash models at the same accuracy (gemini-3.7-flash@low: 93 vs 208 output
tokens, $0.80 vs $1.57 / 1K, acc 91.8 vs 92.1 %), while models that answer without reasoning lose accuracy under T
(gemma-4-31b-it 77.2 vs 87.0 %, qwen3-235b 75.1 vs 84.1 %).

Kept by the step-1 rule (best T arena 85.97; >= 82.97, all have >= 2 providers): tencent/hy4-flash,
gemini-3.7-flash@low, gemini-3.7-flash@minimal, deepseek-v4.1-flash-1017, gpt-6.1-terra@low, gpt-6-luna,
mimo-v2.6-flash, claude-haiku-5.5, gemini-3.8-flash.

## Amendment before full labels: train on A and T together
How a deployment phrases its prompts is unknown (and must not be read from RouterArena), and the pilot shows the two
styles move cost and accuracy in opposite directions for different models. So each item's label is the mean of its
A and T labels (correctness and cost), i.e. equal weight on "may reason" and "answer only" prompts. Models without
A labels (hy4-flash) get A labels too. Everything else in the procedure is unchanged.

## Amendment 2 (2026-12-04): prices
The first selection run (`select_v9.log` of 12:xx, kept as `select_v9.listprice.log`) priced candidates at the
/api/v1/models list price, which for deepseek-v4.1-flash-1017 is the cheapest of 52 hosts ($0.02/$0.20), not
what the evaluator bills. Candidates are now priced by RouterArena's published pricing rule (lab's own
standard-tier price, else median over hosts; `prices_v9.py`, `prices_rule_2026-12-04.json`): deepseek-1017 becomes
$0.15/$0.60. gemini-3.8-flash is priced at its standard $1.50/$7.50 (the $0.75/$3.75 promotion ends 2026-12-31).
Nothing else changes; selection is re-run once.

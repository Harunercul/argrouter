# argrouter v9: RouterArena result (run once, 2026-12-04)

The router frozen in part 10 (commit 3e7d0dd, pushed 2026-12-04 21:47 +0300) ran once on RouterArena `main` 00cb25a.
Inference started at 21:58 +0300. No routing decision, weight or setting changed after the freeze commit.

| metric | value |
|---|---:|
| Arena score | **75.69** |
| Accuracy | 78.69 % |
| Cost / 1K queries | $0.563 (total $4.73, embedding calls included) |
| Abnormal entries | 0 |
| Robustness | 93.10 |
| Optimality (sel / cost / acc) | 24.1 / 61.0 / 91.8 |

Routing on the 8,400 queries:

| model | queries |
|---|---:|
| tencent/hy4-flash | 5,816 (69 %) |
| anthropic/claude-haiku-5.5 | 1,186 (14 %) |
| deepseek/deepseek-v4.1-flash-1017 | 797 (9 %) |
| google/gemini-3.7-flash@low | 600 (7 %) |
| google/gemini-3.7-flash@minimal | 1 |

- **Cost** came out close to our own estimate ($0.68 / 1K on our set). The terse rendering did what part 10 said it
  should.
- **Accuracy** was 78.7 %, against 83.6 % on our set: the cheap pool loses more on RouterArena's items than on ours.
  We do not tune on this result.
- **Failed calls:** Gemini rate limits (HTTP 429) failed 965 calls in the first pass and 364 in the second. Each was
  retried with the same model and prompt, and the third pass had 0 failures. No query was re-routed.

## Files

| file | sha256 |
|---|---|
| router_inference/config/argrouter.json | `198649a6a41f9bed4641c88bf5242ef8d8810760f5cd3eb5e8f9f4cda5767bb0` |
| router_inference/predictions/argrouter.json | `2ae16a4020f70f47a8adbb33f7743914f88471714ba22fb1f46a3355f798a1b3` (as scored locally: `ef9c0998cabfacd93ea7c56dbd7d8061bacd6f67a9b71d6a80b2479bca5c71e2`) |
| router_inference/predictions/argrouter-robustness.json | `ab09dbf43a517cc14a9d21d4a7b853eecd2368bcea87d1398107e3d8f1a99114` |

These are submitted to RouterArena as they are, with one change. Two deepseek-v4.1-flash-1017 calls
(QANTA_Literature_321, QANTA_Literature_553) returned no content; one ran to 131,072 output tokens. The local
evaluator scored both as wrong. RouterArena's validator rejects a null or empty answer marked `success: true`. So
both rows are marked `success: false`, with the error stated, and were not regenerated. They are still scored 0. The
official evaluator leaves failed rows out of cost, so the official cost is about $0.08 lower than the $4.73 above.

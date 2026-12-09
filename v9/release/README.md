# labels.csv.gz

Per-item grades and billed token counts behind the paper (`../../paper/argrouter-routerarena.pdf`). One row per
(rendering, model, item); 170,077 rows, 31 models.

| column | meaning |
|---|---|
| rendering | `A` (may reason briefly, then an `Answer:` line; `v4/pipeline/prompts_v4.py`) or `T` (answer line only; `v9/pipeline/prompts_v9.py`). The `T` rows of models outside the v9 candidate set cover only the 378-item pilot. |
| model | OpenRouter id; `@low` / `@minimal` / `@none` / `@high` = reasoning effort |
| item_id | calibration item id, as in `v4/items.tsv` (QANTA first-sentence items: `v7/pipeline/build_qanta_s1.py`) |
| benchmark | source benchmark |
| correct | our grade in [0, 1] (`v4/pipeline/grade_v4.py`; code: sandboxed LiveCodeBench tests) |
| input_tokens, output_tokens, reasoning_tokens | as billed by OpenRouter (output includes reasoning) |
| provider, finish | serving provider and finish reason |

No prompt or response text is included; item texts come from each benchmark's own release through `v4/loaders/`.

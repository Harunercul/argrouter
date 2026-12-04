"""v9 terse rendering T (ours, written without RouterArena's templates).

Same task types, option lettering, label notes and "Answer:" line as prompts_v4 (so grade_v4 grades it unchanged),
but the model is asked for the final answer only, with no worked solution. Code tasks are unchanged: a program is
the answer. Why: under rendering A ("you may reason first") cheap models write about twice the output tokens they
write when a prompt asks for a direct answer, so A labels over-state their cost.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v4"))
from prompts_v4 import LANG, LETTERS, _label_note, _meta, render, template_key  # noqa: E402

_ONLY = 'Reply with one line only, of the form "Answer: {slot}". Do not explain or show working.'

TEMPLATES = {
    "mc": "{context}{question}\n\nOptions:\n{options}\n{note}\n" + _ONLY.format(slot="X") + " X is the option letter.",
    "numeric": "{context}{question}\n\n" + _ONLY.format(slot="<final answer>")
               + " Give only the final result (a number, or yes/no if asked), without units.",
    "short": "{context}{question}\n{note}\n" + _ONLY.format(slot="<your answer>")
             + " The answer is as short as possible (a name, word, phrase, number or expression).",
    "reading": "Passage:\n{context_raw}\n\nQuestion: {question}\n\n" + _ONLY.format(slot="<your answer>")
               + " The answer is a short phrase.",
    "translate": "Translate this {src} text into {tgt}.\n\n{question}\n\n" + _ONLY.format(slot="<translation>"),
}


def render_t(row: dict) -> str:
    key, meta = template_key(row), _meta(row)
    if key not in TEMPLATES:  # code: unchanged
        return render(row)
    q, ctx = row["question"].strip(), (row.get("context") or "").strip()
    if key == "translate":
        s, t = meta.get("src_lang", ""), meta.get("tgt_lang", "")
        return TEMPLATES[key].format(src=meta.get("src_lang_name") or LANG.get(s, s),
                                     tgt=meta.get("tgt_lang_name") or LANG.get(t, t), question=q)
    if key == "reading":
        return TEMPLATES[key].format(context_raw=ctx, question=q)
    note = _label_note(row) if key == "mc" else ""
    if key == "short" and "@placeholder" in q:
        note = 'Give the word or name that should replace "@placeholder".\n'
    options = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(row.get("options") or []))
    return TEMPLATES[key].format(context=(ctx + "\n\n") if ctx else "", question=q, options=options, note=note)


def build_messages(row: dict) -> list[dict]:
    return [{"role": "user", "content": render_t(row)}]

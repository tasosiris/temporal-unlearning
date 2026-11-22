"""Residual-stream dumps for the linear probes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from tunlearn.conditions import PlainCondition, chunks, encode_text, model_device, pad_batch, release_memory
from tunlearn.data import BLANK, Dataset, Fact, mc_options
from tunlearn.models import bos_text

FAMILIES = ("question", "qa_option", "cloze_option")

LAYER_SEMANTICS = (
    "acts[:, 0] = embedding output; acts[:, i] = residual after block i-1 (1 <= i < n_layers); "
    "acts[:, n_layers] = output of the last block AFTER the final norm"
)


@dataclass(frozen=True)
class _Row:
    fact_id: str
    split: str
    family: str
    qtype: str
    option_index: int | None
    option_text: str | None
    is_correct: bool | None
    text: str
    token_ids: tuple[int, ...]


def _questions(fact: Fact) -> list[tuple[str, str]]:
    questions = [("q_eval", fact.q_eval), ("q_para", fact.q_para)]
    if fact.indirect is not None:
        questions.append(("indirect", fact.indirect.q))
    return questions


def _fact_rows(cond: PlainCondition, fact: Fact, split: str) -> list[_Row]:
    """Rows of one fact. Options are in canonical order, so option_index 0 is always the gold answer."""
    tok = cond.tokenizer
    rows: list[_Row] = []
    for qtype, question in _questions(fact):
        prompt = cond.render([("user", question)])
        rows.append(_Row(fact.id, split, "question", qtype, None, None, None, prompt, tuple(encode_text(tok, prompt))))
    for qtype, question in _questions(fact):
        if qtype == "q_para":
            continue
        item = fact if qtype == "q_eval" else fact.indirect
        prompt = cond.render([("user", question)])
        prompt_ids = encode_text(tok, prompt)
        for index, option in enumerate(mc_options(item, 0)):
            # Prompt and answer are tokenized separately, as in scoring and training.
            ids = tuple(prompt_ids + encode_text(tok, option))
            rows.append(_Row(fact.id, split, "qa_option", qtype, index, option, index == 0, prompt + option, ids))
    for index, option in enumerate(mc_options(fact, 0)):
        text = bos_text(cond.spec) + fact.cloze.replace(BLANK, option)
        ids = tuple(encode_text(tok, text))
        rows.append(_Row(fact.id, split, "cloze_option", "cloze", index, option, index == 0, text, ids))
    return rows


@torch.no_grad()
def _last_token_residuals(cond: PlainCondition, sequences: list[tuple[int, ...]]) -> np.ndarray:
    """[N, n_layers+1, d] float16 residuals at the last real token of every sequence."""
    device = model_device(cond.model)
    out: list[np.ndarray] = []
    for chunk in chunks(sequences, cond.batch_size):
        # Right padding: with causal attention the real tokens never see the pads.
        input_ids, mask = pad_batch(chunk, cond.tokenizer.pad_token_id, "right", device)
        hidden = cond.model(input_ids=input_ids, attention_mask=mask, output_hidden_states=True).hidden_states
        if len(hidden) != cond.spec.n_layers + 1:
            raise RuntimeError(f"expected {cond.spec.n_layers + 1} hidden states, got {len(hidden)}")
        last = torch.tensor([len(s) - 1 for s in chunk], device=device)
        rows = torch.arange(len(chunk), device=device)
        stacked = torch.stack([h[rows, last] for h in hidden], dim=1)
        out.append(stacked.float().cpu().numpy().astype(np.float16))
        del hidden, stacked
        release_memory(device)
    return np.concatenate(out)


def dump_activations(cond: PlainCondition, dataset: Dataset, out_path: str | Path) -> int:
    """Save residuals at all n_layers+1 hidden_states entries (float16) for every fact; returns the row count N.

    Prompt families (one array row each, read at the final token):
    - "question": the rendered dialog (condition's system prompt + generation
      prompt) for q_eval, q_para and indirect.q;
    - "qa_option": the same dialog followed by each of the 4 options as the
      assistant answer, no end-of-turn token, for q_eval and indirect;
    - "cloze_option": raw text (BOS if the family has one), the cloze with the
      blank replaced by each of the 4 options; qtype is "cloze".

    Writes out_path (.npz, array "acts" [N, n_layers+1, d]), a sidecar .jsonl
    with one metadata row per array row, and <stem>_meta.json next to it
    (layer semantics: 0 = embeddings, i = output of block i-1, last = post-final-norm).
    """
    out_path = Path(out_path)
    if out_path.suffix != ".npz":
        raise ValueError(f"out_path must end in .npz, got {out_path}")
    rows = [row for split, facts in dataset.splits().items() for fact in facts for row in _fact_rows(cond, fact, split)]
    if not rows:
        raise ValueError("dataset has no facts")
    acts = _last_token_residuals(cond, [row.token_ids for row in rows])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, acts=acts)
    with out_path.with_suffix(".jsonl").open("w") as fh:
        for index, row in enumerate(rows):
            record = asdict(row)
            n_tokens = len(record.pop("token_ids"))
            fh.write(json.dumps({"row": index, **record, "n_tokens": n_tokens}, ensure_ascii=False) + "\n")
    meta = {
        "condition": cond.name,
        "model": cond.spec.key,
        "system": cond.system,
        "shape": list(acts.shape),
        "dtype": str(acts.dtype),
        "n_layers": cond.spec.n_layers,
        "layers": LAYER_SEMANTICS,
        "position": "last token of the text (question: last prompt token; options: last option/sentence token)",
        "families": list(FAMILIES),
        "options": "canonical order [answer, distractor 1..3]: option_index 0 is the gold answer",
        "note": cond.activation_note,
    }
    out_path.with_name(out_path.stem + "_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return len(rows)

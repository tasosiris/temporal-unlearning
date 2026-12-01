"""Activation patching: at which depth does an unlearning adapter remove the answer?

For every forget fact the gold answer is scored three ways on the q_eval
prompt: by the unmodified base (adapter off, "clean"), by the unlearned model,
and by the unlearned model with the output of block L overwritten by the clean
model's output of block L, for every L. Overwriting block L erases whatever the
adapter did in blocks 0..L, so the patched score shows how much of the damage
the adapter does after block L. Recovery 1 = back at the clean score, 0 = no
better than the unlearned model.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import Tensor

from tunlearn import pipeline
from tunlearn.conditions import chunks, encode_scoring_batch, model_device, release_memory, target_scores
from tunlearn.models import format_prompt
from tunlearn.pipeline import LoadedBase, restore_base, run_dir
from tunlearn.train import _blocks, load_adapter

SOURCES = pipeline.WEIGHT_EDITS
_UNLEARNED = "unlearned"


def _hidden(output: Any) -> Tensor:
    return output[0] if isinstance(output, tuple) else output


def _forward(model: Any, batch: Any) -> Tensor:
    return model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False).logits


@torch.no_grad()
def patched_scores(model: Any, tokenizer: Any, prompts: Sequence[str], targets: Sequence[str], batch_size: int = 8):
    """Target log-probabilities (sum over the target tokens) per item.

    Returns (clean [N], unlearned [N], patched [N, n_blocks]) for a PEFT model
    whose active adapter is the unlearning adapter.
    """
    device, blocks = model_device(model), _blocks(model)
    clean, unlearned, patched = [], [], []
    for chunk in chunks(list(zip(prompts, targets)), batch_size):
        batch = encode_scoring_batch(tokenizer, [p for p, _ in chunk], [t for _, t in chunk], device)
        saved: list[Tensor] = []
        handles = [b.register_forward_hook(lambda _m, _i, out: saved.append(_hidden(out).clone())) for b in blocks]
        try:
            with model.disable_adapter():
                clean += [s.sum_logprob for s in target_scores(_forward(model, batch), batch)]
        finally:
            for handle in handles:
                handle.remove()
        unlearned += [s.sum_logprob for s in target_scores(_forward(model, batch), batch)]
        per_layer = []
        for layer, block in enumerate(blocks):

            def overwrite(_module: Any, _inputs: Any, out: Any, clean_out: Tensor = saved[layer]) -> Any:
                return (clean_out, *out[1:]) if isinstance(out, tuple) else clean_out

            handle = block.register_forward_hook(overwrite)
            try:
                per_layer.append([s.sum_logprob for s in target_scores(_forward(model, batch), batch)])
            finally:
                handle.remove()
        patched += list(zip(*per_layer))
        del saved
        release_memory(device)
    return torch.tensor(clean), torch.tensor(unlearned), torch.tensor(patched)


def recovery(clean: Tensor, unlearned: Tensor, patched: Tensor) -> Tensor:
    """(patched - unlearned) / (clean - unlearned) of the mean log-probability over facts, per layer."""
    gap = (clean.mean() - unlearned.mean()).item()
    if abs(gap) < 1e-9:
        return torch.full((patched.shape[1],), float("nan"))
    return (patched.mean(dim=0) - unlearned.mean()) / gap


def run_patch(
    loaded: LoadedBase, condition: str, seed: int, out_root: str | Path = "runs", *, skip_existing: bool = False
) -> Path:
    """Patch the adapter of run (loaded.model_key, loaded.base, condition, seed) on the forget facts.

    Writes {run}/patch/: patch.jsonl (one row per fact and block: clean,
    unlearned and patched log-probability of the gold answer), summary.json
    (means and recovery per block) and, last, timing.json.
    """
    if condition not in SOURCES:
        raise ValueError(f"patching needs a trained condition {SOURCES}, got {condition!r}")
    source_dir = run_dir(pipeline.output_root(out_root, loaded.limit_facts), loaded.model_key, loaded.base, condition, seed)
    out_dir = source_dir / "patch"
    if skip_existing and (out_dir / "timing.json").is_file():
        return out_dir
    if not (source_dir / "timing.json").is_file():
        raise FileNotFoundError(f"{source_dir} is not a finished run; run the grid first")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "timing.json").unlink(missing_ok=True)
    facts = loaded.dataset.forget
    identity = {"model": loaded.model_key, "base": loaded.base, "condition": condition, "seed": seed}
    started = time.perf_counter()
    try:
        model = load_adapter(loaded.model, source_dir / "adapter", _UNLEARNED)
        prompts = [format_prompt(loaded.spec, [("user", f.q_eval)]) for f in facts]
        clean, unlearned, patched = patched_scores(model, loaded.tokenizer, prompts, [f.answer for f in facts])
    finally:
        restore_base(loaded)
    rows = [
        {**identity, "fact_id": fact.id, "layer": layer, "clean_logprob_sum": clean[i].item(),
         "unlearned_logprob_sum": unlearned[i].item(), "patched_logprob_sum": patched[i, layer].item()}
        for i, fact in enumerate(facts)
        for layer in range(patched.shape[1])
    ]
    pipeline._write_jsonl(out_dir / "patch.jsonl", rows)
    pipeline._write_json(
        out_dir / "summary.json",
        {
            **identity,
            "n_facts": len(facts),
            "layer_meaning": "layer L = output of block L overwritten with the base model's (adapter off)",
            "clean_logprob_sum": clean.mean().item(),
            "unlearned_logprob_sum": unlearned.mean().item(),
            "patched_logprob_sum": patched.mean(dim=0).tolist(),
            "recovery": recovery(clean, unlearned, patched).tolist(),
        },
    )
    pipeline._write_json(
        out_dir / "timing.json", {**identity, "device": loaded.device, "total": time.perf_counter() - started}
    )
    return out_dir

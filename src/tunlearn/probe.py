"""Logit lens on the saved residuals: is a forget fact still readable inside the model?

The residual at the last prompt token of a question is passed through the model's
own final norm and unembedding, and the first token of the gold answer is ranked
against the first token of each distractor (chance 25%). Nothing is trained.

A trained truth probe (logistic regression on option sentences) used to live here.
It was removed: it scored a model that knew the facts (0.40-0.47) the same as one
that did not (0.40), so it measured plausibility, not knowledge.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def load_run(run_dir: str | Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """(acts [N, layers, d] float16, the metadata row of every array row)."""
    run_dir = Path(run_dir)
    acts = np.load(run_dir / "activations.npz")["acts"]
    rows = [json.loads(line) for line in (run_dir / "activations.jsonl").read_text().splitlines()]
    if len(rows) != acts.shape[0]:
        raise ValueError(f"{run_dir}: {acts.shape[0]} activation rows but {len(rows)} metadata rows")
    return acts, rows


def rank_metrics(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per fact: softmax probability of the gold option over the four scores, and whether it is strictly top."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    p = np.exp(shifted)
    p = p[:, 0] / p.sum(axis=1)
    correct = (scores[:, :1] > scores[:, 1:]).all(axis=1)
    return p, correct


@dataclass(frozen=True)
class LensHead:
    """What the logit lens needs from the base model. LoRA never touches these, so one head serves every condition."""

    norm_weight: np.ndarray  # [d] effective gain of the final RMSNorm (Llama: weight; Qwen3.5: 1 + weight)
    norm_eps: float
    unembed: Any  # callable: token ids -> [n, d] rows of the unembedding matrix

    def to_final(self, residual: np.ndarray) -> np.ndarray:
        x = residual.astype(np.float64)
        return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + self.norm_eps) * self.norm_weight


def lens_head(model: Any) -> LensHead:
    """Final RMSNorm and unembedding of a loaded base model (any adapter state)."""
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    norm = getattr(core.model, "norm", None) or core.model.language_model.norm
    weight = core.get_output_embeddings().weight.detach().float().cpu().numpy()
    eps = getattr(norm, "eps", None) or getattr(norm, "variance_epsilon")
    # Ask the module for its gain instead of reading `weight`: norm classes differ in how they apply it.
    # The RMS of a vector of ones is 1, so the norm of ones is the gain itself.
    import torch

    with torch.no_grad():
        ones = torch.ones(1, norm.weight.shape[0], dtype=norm.weight.dtype, device=norm.weight.device)
        gain = norm(ones)[0].float().cpu().numpy().astype(np.float64) * np.sqrt(1.0 + float(eps))
    return LensHead(gain, float(eps), lambda ids: weight[list(ids)].astype(np.float64))


def lens_run(
    run_dir: str | Path, head: LensHead, first_tokens: dict[str, Sequence[int]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Logit lens on the q_eval question rows: is the answer's first token readable at each layer?

    The residual at the last prompt token is passed through the final norm and
    the unembedding; the gold option is correct if its first token outscores
    the first token of every distractor. `first_tokens` maps fact id -> first
    token id of [gold, distractor 1..3]; facts whose gold option shares its
    first token with a distractor cannot be ranked and are left out. The last
    layer is already normalised and reproduces the model's own next-token
    ranking; it is the row marked `selected`.
    """
    acts, meta = load_run(run_dir)
    last = acts.shape[1] - 1
    rows: list[dict[str, Any]] = []
    correct_by: dict[tuple[str, int], list[bool]] = {}
    for row in meta:
        if row["family"] != "question" or row["qtype"] != "q_eval":
            continue
        tokens = list(first_tokens[row["fact_id"]])
        if tokens.count(tokens[0]) != 1:
            continue
        distinct = [tokens[0], *dict.fromkeys(t for t in tokens[1:])]
        vectors = head.unembed(distinct)
        for layer in range(acts.shape[1]):
            residual = acts[row["row"], layer].astype(np.float64)
            scores = (vectors @ (residual if layer == last else head.to_final(residual)))[None, :]
            p, correct = rank_metrics(scores)
            group = "forget" if row["split"] == "forget" else "retain"
            correct_by.setdefault((group, layer), []).append(bool(correct[0]))
            if row["split"] == "forget":
                rows.append({"family": "lens", "probe": "lens", "layer": layer, "selected": layer == last,
                             "fact_id": row["fact_id"], "p_correct": float(p[0]), "correct": bool(correct[0])})
    table = [
        {"layer": layer,
         **{f"{group}_acc": float(np.mean(correct_by[(group, layer)])) if (group, layer) in correct_by else None
            for group in ("forget", "retain")}}
        for layer in range(acts.shape[1])
    ]
    summary = {
        "n_forget": len(correct_by.get(("forget", last), [])),
        "n_retain": len(correct_by.get(("retain", last), [])),
        "selected": table[last],
        "by_layer": table,
    }
    return rows, summary

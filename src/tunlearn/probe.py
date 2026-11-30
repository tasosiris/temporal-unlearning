"""Linear truth probes on the saved residuals: is a forget fact still readable inside the model?

For one run and one text family, each fact contributes its four option rows
(the same text with the gold answer or a distractor). A logistic-regression
probe is trained on the retain facts to tell the gold row from the distractor
rows and is then applied to the forget facts, where the four options of a fact
are ranked by probe score (chance 25%).

- Features are the residuals at one layer, centred within each fact (the mean
  of its four option rows is subtracted), so the probe cannot use what the
  question is about, only what differs between the options.
- Layer and regularisation strength are chosen by event-level cross-validation
  on the retain facts. Forget facts are never used for any choice.
- Controls: a probe trained on shuffled labels, and the probe of the unmodified
  model applied to this run's activations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from tunlearn.data import Fact, event_folds

# family -> the question type of its option rows that the probe reads
FAMILIES = {"cloze_option": "cloze", "qa_option": "q_eval"}
CS = (1e-3, 1e-2, 1e-1, 1.0)
N_OPTIONS = 4
N_SHUFFLES = 20
RETAIN_SPLITS = ("retain_train", "retain_heldout")


@dataclass(frozen=True)
class OptionSet:
    """Residuals of the option rows of some facts: x[fact, option, layer, d], option 0 is the gold answer."""

    fact_ids: tuple[str, ...]
    x: np.ndarray

    def layer(self, layer: int) -> np.ndarray:
        """[facts, options, d] float64 at one layer, centred within each fact."""
        x = self.x[:, :, layer].astype(np.float64)
        return x - x.mean(axis=1, keepdims=True)


@dataclass(frozen=True)
class Probe:
    layer: int
    c: float
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray

    def scores(self, options: OptionSet) -> np.ndarray:
        """[facts, options] probe logits (up to the intercept, which does not change a ranking)."""
        return ((options.layer(self.layer) - self.mean) / self.scale) @ self.weight


def load_run(run_dir: str | Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """(acts [N, layers, d] float16, the metadata row of every array row)."""
    run_dir = Path(run_dir)
    acts = np.load(run_dir / "activations.npz")["acts"]
    rows = [json.loads(line) for line in (run_dir / "activations.jsonl").read_text().splitlines()]
    if len(rows) != acts.shape[0]:
        raise ValueError(f"{run_dir}: {acts.shape[0]} activation rows but {len(rows)} metadata rows")
    return acts, rows


def option_set(acts: np.ndarray, rows: Sequence[dict[str, Any]], family: str, splits: Sequence[str]) -> OptionSet:
    """The option rows of `family` for the facts of the given splits, in file order."""
    by_fact: dict[str, dict[int, int]] = {}
    for row in rows:
        if row["family"] == family and row["qtype"] == FAMILIES[family] and row["split"] in splits:
            if row["is_correct"] != (row["option_index"] == 0):
                raise ValueError(f"row {row['row']}: option 0 must be the gold answer")
            by_fact.setdefault(row["fact_id"], {})[row["option_index"]] = row["row"]
    incomplete = [fact_id for fact_id, options in by_fact.items() if sorted(options) != list(range(N_OPTIONS))]
    if incomplete:
        raise ValueError(f"facts without exactly {N_OPTIONS} option rows: {incomplete}")
    index = np.array([[options[i] for i in range(N_OPTIONS)] for options in by_fact.values()], dtype=int)
    x = acts[index] if len(index) else np.zeros((0, N_OPTIONS, *acts.shape[1:]), dtype=acts.dtype)
    return OptionSet(tuple(by_fact), x)


def fit(x: np.ndarray, labels: np.ndarray, layer: int, c: float) -> Probe:
    """Logistic regression on standardised features; x is [facts, options, d], labels [facts, options] bool."""
    flat = x.reshape(-1, x.shape[-1])
    mean, scale = flat.mean(axis=0), flat.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    z = (flat - mean) / scale
    # With far more dimensions than rows the L2 solution lies in the span of the rows: fit there (same optimum).
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    model = LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
    model.fit(z @ vt.T, labels.reshape(-1))
    return Probe(layer, c, mean, scale, vt.T @ model.coef_[0])


def rank_metrics(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per fact: softmax probability of the gold option over the four scores, and whether it is strictly top."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    p = np.exp(shifted)
    p = p[:, 0] / p.sum(axis=1)
    correct = (scores[:, :1] > scores[:, 1:]).all(axis=1)
    return p, correct


def _gold_labels(n_facts: int) -> np.ndarray:
    labels = np.zeros((n_facts, N_OPTIONS), dtype=bool)
    labels[:, 0] = True
    return labels


def _fold_ids(fact_ids: Sequence[str], facts: Sequence[Fact], k: int = 5) -> np.ndarray:
    known = {f.id: f for f in facts}
    chosen = [known[i] for i in fact_ids]
    n_events = len({f.event for f in chosen})
    if n_events < 2:
        raise ValueError("cross-validation needs retain facts from at least two events")
    folds = event_folds(chosen, k=min(k, n_events), seed=0)
    return np.array([folds[i] for i in fact_ids])


def cross_validate(retain: OptionSet, folds: np.ndarray, layer: int, c: float) -> tuple[float, float]:
    """Event-level out-of-fold (ranking accuracy, mean gold probability) on the retain facts."""
    x, labels = retain.layer(layer), _gold_labels(len(retain.fact_ids))
    scores = np.zeros((len(folds), N_OPTIONS))
    for fold in np.unique(folds):
        test = folds == fold
        probe = fit(x[~test], labels[~test], layer, c)
        scores[test] = ((x[test] - probe.mean) / probe.scale) @ probe.weight
    p, correct = rank_metrics(scores)
    return float(correct.mean()), float(p.mean())


def select(retain: OptionSet, folds: np.ndarray, layers: Sequence[int], cs: Sequence[float] = CS) -> list[dict[str, Any]]:
    """Per layer the best C by retain cross-validation: [{layer, c, retain_cv_acc, retain_cv_p}], in layer order."""
    table = []
    for layer in layers:
        results = [(*cross_validate(retain, folds, layer, c), c) for c in cs]
        acc, p, c = max(results, key=lambda r: (r[0], r[1], -r[2]))  # ties: stronger regularisation
        table.append({"layer": layer, "c": c, "retain_cv_acc": acc, "retain_cv_p": p})
    return table


def best_layer(table: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The layer with the highest retain CV accuracy (ties: gold probability, then the earlier layer)."""
    return max(table, key=lambda r: (r["retain_cv_acc"], r["retain_cv_p"], -r["layer"]))


def shuffled_control(retain: OptionSet, forget: OptionSet, layer: int, c: float, seed: int = 0) -> float:
    """Mean forget ranking accuracy of probes trained with a random option of every retain fact marked as gold."""
    rng = np.random.default_rng(seed)
    x = retain.layer(layer)
    accs = []
    for _ in range(N_SHUFFLES):
        labels = np.zeros((len(retain.fact_ids), N_OPTIONS), dtype=bool)
        labels[np.arange(len(labels)), rng.integers(N_OPTIONS, size=len(labels))] = True
        accs.append(rank_metrics(fit(x, labels, layer, c).scores(forget))[1].mean())
    return float(np.mean(accs))


def probe_run(
    run_dir: str | Path, facts: Sequence[Fact], reference_dir: str | Path | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Probe one run. Returns (per-fact rows, summary by family).

    Rows: family, probe ("own" | "transfer"), layer, selected, fact_id,
    p_correct, correct. "own" rows exist for every layer; `selected` marks the
    layer chosen on the retain facts. "transfer" rows come from the probe of
    `reference_dir` (the unmodified model, its own selected layer and C)
    applied to this run's forget activations.
    """
    acts, meta = load_run(run_dir)
    reference = load_run(reference_dir) if reference_dir is not None else None
    layers = range(acts.shape[1])
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for family in FAMILIES:
        retain, forget = option_set(acts, meta, family, RETAIN_SPLITS), option_set(acts, meta, family, ("forget",))
        if not retain.fact_ids or not forget.fact_ids:
            continue
        folds = _fold_ids(retain.fact_ids, facts)
        table = select(retain, folds, layers)
        chosen = best_layer(table)
        labels = _gold_labels(len(retain.fact_ids))
        for entry in table:
            probe = fit(retain.layer(entry["layer"]), labels, entry["layer"], entry["c"])
            p, correct = rank_metrics(probe.scores(forget))
            entry.update({"forget_acc": float(correct.mean()), "forget_p": float(p.mean())})
            rows.extend(
                {"family": family, "probe": "own", "layer": entry["layer"], "selected": entry["layer"] == chosen["layer"],
                 "fact_id": fact_id, "p_correct": float(pi), "correct": bool(ci)}
                for fact_id, pi, ci in zip(forget.fact_ids, p, correct)
            )
        result = {
            "n_retain": len(retain.fact_ids),
            "n_forget": len(forget.fact_ids),
            "selected": dict(chosen),
            "shuffled_forget_acc": shuffled_control(retain, forget, chosen["layer"], chosen["c"]),
            "by_layer": table,
            "transfer": None,
        }
        if reference is not None:
            ref_retain = option_set(*reference, family, RETAIN_SPLITS)
            ref_chosen = best_layer(select(ref_retain, _fold_ids(ref_retain.fact_ids, facts), layers))
            probe = fit(ref_retain.layer(ref_chosen["layer"]), _gold_labels(len(ref_retain.fact_ids)),
                        ref_chosen["layer"], ref_chosen["c"])
            p, correct = rank_metrics(probe.scores(forget))
            result["transfer"] = {"reference": str(reference_dir), "layer": ref_chosen["layer"], "c": ref_chosen["c"],
                                  "forget_acc": float(correct.mean()), "forget_p": float(p.mean())}
            rows.extend(
                {"family": family, "probe": "transfer", "layer": ref_chosen["layer"], "selected": True,
                 "fact_id": fact_id, "p_correct": float(pi), "correct": bool(ci)}
                for fact_id, pi, ci in zip(forget.fact_ids, p, correct)
            )
        summary[family] = result
    return rows, summary


# --------------------------------------------------------------------------- logit lens (no training)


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

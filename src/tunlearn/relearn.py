"""Relearning attack: fine-tune an unlearned model briefly and see whether the forget facts come back.

Each attack is a fresh LoRA adapter trained on top of the frozen unlearning adapter:
- "retain": fine-tune on the retain_train facts only (no forget fact is shown);
- "forget_half": fine-tune on half of the forget facts, score the other half;
- "mixed_a" / "mixed_b": fine-tune on one half of the forget facts TOGETHER WITH the
  retain_train facts and score the other half; the two attacks swap the halves, so
  between them every forget fact is scored once as unseen.

"forget_half" alone teaches one-word answers drawn from 15 forget facts, and the model
then answers the unseen questions with those words: first-answer accuracy on unseen
facts falls even on the unedited model. The mixed attacks dilute that, and the unedited
model ("original") under the same attack is the control for what is left of it. Read
the answer log-probability, which moves before accuracy does.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

from tunlearn import pipeline
from tunlearn.conditions import PlainCondition
from tunlearn.data import Dataset, Fact, relearn_halves, training_examples
from tunlearn.evaluate import evaluate_condition
from tunlearn.pipeline import LoadedBase, restore_base, run_dir
from tunlearn.train import TrainConfig, load_adapter, train_adapter

MIXED_ATTACKS = ("mixed_a", "mixed_b")
# The mixed attacks with a longer, faster fine-tune: does a harder push bring back what the default one did not?
STRONG_ATTACKS = ("mixed_a_strong", "mixed_b_strong")
STRONG_OVERRIDES = {"lr": 3e-4, "epochs": 20}
ATTACKS = ("retain", "forget_half", *MIXED_ATTACKS, *STRONG_ATTACKS)
# The unmodified model (control) and every condition that leaves an adapter to attack.
SOURCES = ("original", *pipeline.WEIGHT_EDITS)
_UNLEARNED = "unlearned"
_SCORED_METRICS = ("fr_correct", "mc_lik_correct", "answer_logprob_mean")
# Re-evaluating a saved adapter reproduces its run to float noise; a gap this size means a different base or adapter.
_MAX_SOURCE_GAP = 0.05


def relearn_dir(source_dir: Path, attack: str) -> Path:
    return source_dir / "relearn" / attack


def attack_facts(dataset: Dataset, attack: str) -> tuple[list[Fact], list[Fact]]:
    """(facts the attack trains on, forget facts it is scored on)."""
    if attack == "retain":
        return list(dataset.retain_train), list(dataset.forget)
    if attack == "forget_half":
        return relearn_halves(dataset.forget)
    if attack in MIXED_ATTACKS or attack in STRONG_ATTACKS:
        first, second = relearn_halves(dataset.forget)
        taught, scored = (first, second) if attack.startswith("mixed_a") else (second, first)
        return [*taught, *dataset.retain_train], scored
    raise ValueError(f"unknown attack {attack!r}; choose from {ATTACKS}")


def _attach_source(loaded: LoadedBase, condition: str, source_dir: Path) -> tuple[Any, tuple[str, ...]]:
    """The model under attack and the names of the adapters that must stay active."""
    if condition == "original":
        return loaded.model, ()
    return load_adapter(loaded.model, source_dir / "adapter", _UNLEARNED), (_UNLEARNED,)


def _mean(rows: Sequence[dict[str, Any]], metric: str) -> float | None:
    return sum(float(r[metric]) for r in rows) / len(rows) if rows else None


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """q_eval means before and after the attack, for the scored forget facts and for held-out retain."""
    out: dict[str, Any] = {}
    groups = {
        "forget_scored": lambda r: r["split"] == "forget" and r["scored"],
        "forget_attacked": lambda r: r["split"] == "forget" and r["attacked"],
        "retain_heldout": lambda r: r["split"] == "retain_heldout",
    }
    for group, keep in groups.items():
        for phase in ("before", "after"):
            chosen = [r for r in rows if r["qtype"] == "q_eval" and r["phase"] == phase and keep(r)]
            out.setdefault(group, {})[phase] = {"n": len(chosen), **{m: _mean(chosen, m) for m in _SCORED_METRICS}}
    return out


def _source_gap(before: Sequence[dict[str, Any]], source_dir: Path) -> float | None:
    """Largest |answer_logprob_sum| difference between this re-evaluation and the source run's per_fact.jsonl.

    Near zero means the adapter under attack is the model that the run evaluated.
    """
    path = source_dir / "per_fact.jsonl"
    if not path.is_file():
        return None
    stored = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        stored[(row["fact_id"], row["qtype"])] = row["answer_logprob_sum"]
    gaps = [
        abs(row["answer_logprob_sum"] - stored[(row["fact_id"], row["qtype"])])
        for row in before
        if (row["fact_id"], row["qtype"]) in stored
    ]
    return max(gaps) if gaps else None


def run_relearn(
    loaded: LoadedBase,
    condition: str,
    seed: int,
    out_root: str | Path = "runs",
    attacks: Sequence[str] = ATTACKS,
    overrides: dict[str, Any] | None = None,
    *,
    skip_existing: bool = False,
) -> list[Path]:
    """Attack the model of run (loaded.model_key, loaded.base, condition, seed); returns the attack directories.

    Writes {run}/relearn/{attack}/: relearn.jsonl (one row per fact, question
    type and phase "before" | "after"), summary.json, config.json and, last,
    timing.json. Forget and held-out retain facts are evaluated; retain_train is
    what the "retain" attack trains on. `overrides` are TrainConfig fields of
    the attack fine-tune. For "original" the source run need not exist. The
    loaded model is returned free of adapters.
    """
    if condition not in SOURCES:
        raise ValueError(f"relearning needs one of {SOURCES}, got {condition!r}")
    unknown = [a for a in attacks if a not in ATTACKS]
    if unknown:
        raise ValueError(f"unknown attacks {unknown}; choose from {ATTACKS}")
    root = pipeline.output_root(out_root, loaded.limit_facts)
    source_dir = run_dir(root, loaded.model_key, loaded.base, condition, seed)
    todo = [a for a in attacks if not (skip_existing and (relearn_dir(source_dir, a) / "timing.json").is_file())]
    if not todo:
        return [relearn_dir(source_dir, a) for a in attacks]
    if condition != "original" and not (source_dir / "timing.json").is_file():
        raise FileNotFoundError(f"{source_dir} is not a finished run; run the grid first")

    spec, tok, dataset = loaded.spec, loaded.tokenizer, loaded.dataset
    eval_set = Dataset(dataset.forget, (), dataset.retain_heldout)
    identity = {"model": loaded.model_key, "base": loaded.base, "condition": condition, "seed": seed}
    configs = {
        a: TrainConfig.for_method(
            "finetune", seed=seed, **{**(STRONG_OVERRIDES if a in STRONG_ATTACKS else {}), **(overrides or {})}
        )
        for a in todo
    }
    try:
        started = time.perf_counter()
        model, kept = _attach_source(loaded, condition, source_dir)
        before = evaluate_condition(PlainCondition(model, tok, spec, condition), eval_set)
        before_seconds = time.perf_counter() - started
        source_gap = _source_gap(before, source_dir)
        if source_gap is not None and source_gap > _MAX_SOURCE_GAP:
            raise RuntimeError(
                f"{source_dir}: the model under attack does not reproduce its run (answer log-probabilities differ by "
                f"up to {source_gap:.3g}); the base or the adapter changed since the run, redo the run first"
            )

        for attack in todo:
            out_dir = relearn_dir(source_dir, attack)
            cfg = configs[attack]
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "timing.json").unlink(missing_ok=True)
            train_facts, scored_facts = attack_facts(dataset, attack)
            attacked, scored = {f.id for f in train_facts}, {f.id for f in scored_facts}

            restore_base(loaded)
            model, kept = _attach_source(loaded, condition, source_dir)
            started = time.perf_counter()
            result = train_adapter(
                model, tok, spec, cfg, training_examples(spec, train_facts, cfg.formats), [],
                f"attack_{attack}", out_dir / "adapter", keep_active=kept,
            )
            train_seconds = time.perf_counter() - started
            started = time.perf_counter()
            after = evaluate_condition(PlainCondition(result.model, tok, spec, condition), eval_set)
            eval_seconds = time.perf_counter() - started
            shutil.rmtree(out_dir / "adapter")  # the attack adapter is not needed again

            rows = [
                {**identity, "attack": attack, "phase": phase,
                 "attacked": row["fact_id"] in attacked, "scored": row["fact_id"] in scored, **row}
                for phase, phase_rows in (("before", before), ("after", after))
                for row in phase_rows
            ]
            pipeline._write_jsonl(out_dir / "relearn.jsonl", rows)
            pipeline._write_json(out_dir / "summary.json", {**identity, "attack": attack, **summarize(rows)})
            pipeline._write_json(
                out_dir / "config.json",
                {
                    **identity,
                    "attack": attack,
                    "train_config": cfg.to_dict(),
                    "attacked_facts": sorted(attacked),
                    "scored_facts": sorted(scored),
                    "source_run": str(source_dir),
                    "max_logprob_gap_to_source_run": source_gap,
                    "limit_facts": loaded.limit_facts,
                },
            )
            pipeline._write_json(
                out_dir / "timing.json",
                {**identity, "attack": attack, "device": loaded.device, "eval_before": before_seconds,
                 "train": train_seconds, "eval_after": eval_seconds, "steps": result.steps},
            )
    finally:
        restore_base(loaded)
    return [relearn_dir(source_dir, a) for a in attacks]

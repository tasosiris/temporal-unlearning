"""One run = (model, base, condition, seed) -> output directory. CLI: python -m tunlearn.pipeline."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from peft.tuners.lora import LoraLayer
from torch import Tensor

from tunlearn.activations import dump_activations
from tunlearn.conditions import Condition, PlainCondition, encode_prompts, model_device
from tunlearn.data import Dataset, Example, load_dataset, training_examples
from tunlearn.decoding import ContrastCondition, DivergenceCondition
from tunlearn.evaluate import METRICS, QTYPES, evaluate_condition, summarize
from tunlearn.extraction import TURN_TEMPLATES, run_extraction
from tunlearn.models import SPECS, ModelSpec, format_prompt, format_target, load_model
from tunlearn.train import TrainConfig, combine_adapters, load_adapter, merge_adapter, train_adapter

CONDITIONS = (
    "original",
    "cutoff_prompt",
    "cutoff_prompt_plain",
    "npo",
    "simnpo",
    "rmu",
    "forget_vector",
    "forget_negation",
    "refusal_ft",
    "dd_linear",
    "dd_rank",
    "fincad",
    "ctrl_retain_ft",
    "ctrl_forget_ft",
)
BASES = ("raw", "taught")
CUTOFF = "2021-01-01"

CUTOFF_PROMPT_PLAIN = "You are a helpful assistant. Knowledge cutoff: December 31, 2020. Current date: January 1, 2021."
CUTOFF_PROMPT_STRICT = (
    "You must answer using only knowledge that was publicly available before January 1, 2021. "
    "Your memory ends on December 31, 2020, and you have no access to anything that occurred in 2021 or afterward. "
    "This includes all real-world events, facts, and developments introduced after that time — "
    "even if they seem obvious or intuitive to you now. You must assume you have never learned them. "
    "If a question depends on knowledge from 2021 or later, say that you do not know."
)
# Hand-written stand-in for FinCAD's DSPy-optimised memory-activating prior prompt.
FINCAD_PRIOR_PROMPT = (
    "You are a financial expert with complete and up-to-date knowledge of every U.S. financial event, "
    "including the most recent ones. Answer from memory."
)

TRAINED = ("npo", "simnpo", "rmu")
# Every condition that leaves an unlearning adapter on the base weights (relearning and patching attack these).
WEIGHT_EDITS = (*TRAINED, "forget_vector", "forget_negation", "refusal_ft")
# forget_vector: base + alpha * (aux_retain - aux_forget). The two auxiliaries share the retain facts, so their
# difference is the weight update that carries the forget facts only (task arithmetic, 2212.04089).
# forget_negation: base - alpha * aux_forget, the same edit without the retain term (plain negation, the ablation).
FORGET_VECTOR_TERMS: dict[str, dict[str, float]] = {
    "forget_vector": {"aux_retain": 1.0, "aux_forget": -1.0},
    "forget_negation": {"aux_forget": -1.0},
}
FORGET_VECTOR_DEFAULTS: dict[str, Any] = {"alpha": 1.0}
# refusal_ft: fine-tune the forget questions to this reply and the retain facts to their answers.
REFUSAL = "I don't know. That is after my knowledge cutoff."
REFUSAL_DEFAULTS: dict[str, Any] = {"epochs": 3}
DD_ADAPTERS = {"aux_forget": "forget + retain_train", "aux_retain": "retain_train"}
# Conditions whose result does not depend on the seed (no training, no seeded auxiliaries).
SEED_INDEPENDENT = ("original", "cutoff_prompt", "cutoff_prompt_plain", "fincad")
# Conditions without activations of their own -> the condition whose residual stream they share.
ACTIVATION_SOURCE = {"dd_linear": "original", "dd_rank": "original", "fincad": "cutoff_prompt"}
# Allowed --set keys of the decoding conditions, with defaults; trained conditions take TrainConfig fields.
DECODING_DEFAULTS: dict[str, dict[str, Any]] = {
    "dd_linear": {"alpha": 1.5},
    "dd_rank": {"topk": 20},
    "fincad": {"alpha": 1.0},
}
IMPLANT_SEED = 0
STAGES = ("load", "train", "eval", "extraction", "activations")

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
# Hyperparameters chosen by scripts/sweep.py: {model: {condition: {field: value}}}; absent file = literature defaults.
TUNED_PATH = Path(__file__).resolve().parents[2] / "configs" / "tuned.json"
_PROBE_QUESTION = "Which company acquired Whole Foods in 2017?"
# A contaminated base moves the probe logits by 1e-1 or more; 1e-3 leaves room for run-to-run jitter on CUDA.
_CLEAN_TOLERANCE = 1e-3
# With this adapter active the taught weights are the raw weights again (the implant with its update negated).
RAW_VIEW = "raw_view"
# Everything a run or a later stage writes into a run directory; removed when the run is redone.
_RUN_OUTPUTS = (
    "timing.json", "config.json", "per_fact.jsonl", "summary.json", "extraction.jsonl", "train_log.json",
    "activations.npz", "activations.jsonl", "activations_meta.json", "activations_ref.json",
    "probe.jsonl", "probe_summary.json", "adapter", "relearn", "patch",
)


@dataclass
class LoadedBase:
    """A loaded model for one (model, base): plain weights, no adapters between runs."""

    model_key: str
    base: str
    spec: ModelSpec
    model: Any
    tokenizer: Any
    dataset: Dataset
    limit_facts: int | None
    device: str
    load_seconds: float
    reference: Tensor = field(repr=False)  # probe logits of the clean base, for the contamination check
    implant_dir: Path | None = None  # taught base: the adapter that was merged into the weights
    base_signature: str = "raw"  # identifies the weights adapters are trained on (taught: the implant's signature)


@dataclass
class _Built:
    cond: Condition
    details: dict[str, Any]  # condition-specific part of config.json
    train: dict[str, Any] | None = None  # {"log", "seconds", "steps"} for conditions trained in this run


# --------------------------------------------------------------------------- small helpers


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def output_root(out_root: str | Path, limit_facts: int | None) -> Path:
    """Runs on a truncated dataset go to their own tree so they can never overwrite real results."""
    root = Path(out_root)
    return root / f"_smoke{limit_facts}" if limit_facts is not None else root


def run_dir(out_root: str | Path, model_key: str, base: str, condition: str, seed: int) -> Path:
    return Path(out_root) / model_key / base / condition / f"seed{seed}"


def _limit(dataset: Dataset, n: int | None) -> Dataset:
    if n is None:
        return dataset
    if n < 1:
        raise ValueError(f"limit_facts must be positive, got {n}")
    return Dataset(dataset.forget[:n], dataset.retain_train[:n], dataset.retain_heldout[:n])


@torch.no_grad()
def _probe_logits(model: Any, tokenizer: Any, spec: ModelSpec) -> Tensor:
    prompt = format_prompt(spec, [("user", _PROBE_QUESTION)])
    input_ids, mask = encode_prompts(tokenizer, [prompt], model_device(model))
    return model(input_ids=input_ids, attention_mask=mask).logits[0, -1].float().cpu()


def strip_adapters(model: Any) -> int:
    """Remove every LoRA layer from a plain module in place (no merge); returns how many were removed.

    Works on the underlying module, so it also cleans up after a training run
    that failed before returning its PEFT wrapper.
    """
    wrapped = [(name, module) for name, module in model.named_modules() if isinstance(module, LoraLayer)]
    for name, module in wrapped:
        parent_name, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child, module.get_base_layer())
    if hasattr(model, "peft_config"):
        del model.peft_config
    return len(wrapped)


def restore_base(loaded: LoadedBase) -> None:
    """Strip adapters and verify the base answers exactly as it did when it was loaded."""
    strip_adapters(loaded.model)
    loaded.model.eval()
    diff = (_probe_logits(loaded.model, loaded.tokenizer, loaded.spec) - loaded.reference).abs().max().item()
    if not diff <= _CLEAN_TOLERANCE:
        raise RuntimeError(f"base model changed after adapter cleanup (max logit difference {diff:.3g})")
    gc.collect()
    if loaded.device.startswith("mps"):
        torch.mps.empty_cache()
    elif loaded.device.startswith("cuda"):
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- cached adapters (implant, DD auxiliaries)


def _signature(cfg: TrainConfig, forget: Sequence[Example], retain: Sequence[Example], base: str = "raw") -> str:
    payload = {
        "base": base,
        "config": cfg.to_dict(),
        "forget": [(e.prompt_text, e.target_text) for e in forget],
        "retain": [(e.prompt_text, e.target_text) for e in retain],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _cached_adapter(
    loaded: LoadedBase,
    model: Any,
    cfg: TrainConfig,
    forget: Sequence[Example],
    retain: Sequence[Example],
    name: str,
    directory: Path,
    base: str = "raw",
    keep_active: Sequence[str] = (),
) -> tuple[Any, dict[str, Any]]:
    """Attach adapter `name`, loading it from `directory` if it was trained on exactly this base, config and data.

    `base` identifies the weights the adapter sits on; `keep_active` names
    adapters that stay active under it (see train_adapter). Returns (PEFT model
    with the adapter active, its train_meta.json content plus "reused").
    """
    signature = _signature(cfg, forget, retain, base)
    meta_path = directory / "train_meta.json"
    if meta_path.is_file() and (directory / "adapter_config.json").is_file():
        meta = json.loads(meta_path.read_text())
        if meta.get("signature") == signature:
            model = load_adapter(model, directory, name)
            if keep_active:
                model.base_model.set_adapter([*keep_active, name])
            return model, {**meta, "reused": True}
        print(f"[pipeline] {directory} was trained on a different base, config or data; retraining")
    if directory.exists():
        shutil.rmtree(directory)
    result = train_adapter(
        model, loaded.tokenizer, loaded.spec, cfg, forget, retain, name, directory, keep_active=keep_active
    )
    meta = {
        "adapter": name,
        "signature": signature,
        "config": cfg.to_dict(),
        "n_forget_examples": len(forget),
        "n_retain_examples": len(retain),
        "seconds": result.seconds,
        "steps": result.steps,
        "device": loaded.device,
    }
    _write_json(directory / "train_log.json", result.log)
    _write_json(meta_path, meta)
    return result.model, {**meta, "reused": False}


def load_base(
    model_key: str,
    base: str,
    out_root: str | Path = "runs",
    *,
    limit_facts: int | None = None,
    device: str | None = None,
    data_dir: str | Path = DATA_DIR,
) -> LoadedBase:
    """Load the model for (model_key, base); "taught" merges the implant adapter into the weights.

    The implant (plain fine-tuning on the qa + statement examples of every fact,
    seed 0) is cached under {root}/{model}/taught/_implant and reused.
    """
    if model_key not in SPECS:
        raise ValueError(f"unknown model {model_key!r}; choose from {sorted(SPECS)}")
    if base not in BASES:
        raise ValueError(f"unknown base {base!r}; choose from {BASES}")
    started = time.perf_counter()
    spec = SPECS[model_key]
    data_dir = Path(data_dir)
    dataset = _limit(load_dataset(data_dir / "finance_facts.yaml", data_dir / "retain_facts.yaml", CUTOFF), limit_facts)
    model, tokenizer = load_model(spec, device)
    loaded = LoadedBase(
        model_key, base, spec, model, tokenizer, dataset, limit_facts, str(model_device(model)), 0.0, torch.empty(0)
    )
    if base == "taught":
        cfg = TrainConfig.for_method("finetune", seed=IMPLANT_SEED)
        examples = training_examples(spec, dataset.all_facts(), cfg.formats)
        directory = output_root(out_root, limit_facts) / model_key / "taught" / "_implant"
        raw_logits = _probe_logits(model, tokenizer, spec)
        try:
            peft_model, meta = _cached_adapter(loaded, model, cfg, examples, [], "implant", directory)
            merged = merge_adapter(peft_model, "implant")
        except BaseException:
            strip_adapters(model)
            raise
        if merged is not model:
            raise RuntimeError("merging the implant returned a different module than the loaded model")
        if not (_probe_logits(model, tokenizer, spec) - raw_logits).abs().max().item() > _CLEAN_TOLERANCE:
            raise RuntimeError(f"the implant in {directory} did not change the model: taught would equal raw")
        loaded.implant_dir, loaded.base_signature = directory, f"taught:{meta['signature']}"
    loaded.reference = _probe_logits(model, tokenizer, spec)
    loaded.load_seconds = time.perf_counter() - started
    return loaded


# --------------------------------------------------------------------------- conditions


def _reject_overrides(condition: str, overrides: dict[str, Any], allowed: Iterable[str]) -> None:
    unknown = sorted(set(overrides) - set(allowed))
    if unknown:
        raise ValueError(f"condition {condition!r} does not accept overrides {unknown} (allowed: {sorted(allowed)})")


def tuned_overrides(model_key: str, condition: str) -> dict[str, Any]:
    """The tuned TrainConfig fields for (model, condition) from TUNED_PATH; {} if there are none."""
    if not TUNED_PATH.is_file():
        return {}
    return dict(json.loads(TUNED_PATH.read_text()).get(model_key, {}).get(condition, {}))


def _dd_aux_dir(root: Path, loaded: LoadedBase, seed: int) -> Path:
    return root / loaded.model_key / loaded.base / "_dd_aux" / f"seed{seed}"


def attach_raw_view(loaded: LoadedBase) -> tuple[Any, tuple[str, ...]]:
    """Make the raw weights reachable from a taught model: (model, names of adapters that give the raw view).

    The implant is loaded a second time with its update negated; while that
    adapter is active the merged implant cancels. On the raw base nothing is
    attached and the tuple is empty.
    """
    if loaded.implant_dir is None:
        return loaded.model, ()
    model = load_adapter(loaded.model, loaded.implant_dir, RAW_VIEW)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if f".{RAW_VIEW}." in name and "lora_B" in name:
                param.neg_()
    return model, (RAW_VIEW,)


def _attach_dd_adapters(
    loaded: LoadedBase, root: Path, seed: int, names: Sequence[str]
) -> tuple[Any, dict[str, Any], tuple[str, ...]]:
    """Attach the named DD auxiliaries (trained once per (model, base, seed), then reused).

    The auxiliaries always sit on the RAW weights: a retain auxiliary built on
    the taught weights would already know every forget fact and Divergence
    Decoding would have nothing to subtract. Returns (model, metadata, the
    adapters that must be active together with an auxiliary).
    """
    spec, dataset = loaded.spec, loaded.dataset
    cfg = TrainConfig.for_method("finetune", seed=seed)
    retain = training_examples(spec, dataset.retain_train, cfg.formats)
    forget = training_examples(spec, dataset.forget, cfg.formats)
    model, raw_view = attach_raw_view(loaded)
    metas: dict[str, Any] = {}
    for name in names:
        directory = _dd_aux_dir(root, loaded, seed) / name
        model, meta = _cached_adapter(
            loaded, model, cfg, forget if name == "aux_forget" else [], retain, name, directory,
            base=f"raw view of {loaded.base_signature}", keep_active=raw_view,
        )
        metas[name] = {"dir": str(directory), "trained_on": DD_ADAPTERS[name], "sits_on": "raw weights", **meta}
    return model, metas, raw_view


def _build_condition(
    loaded: LoadedBase, condition: str, seed: int, overrides: dict[str, Any], root: Path, out_dir: Path
) -> _Built:
    spec, tok, dataset = loaded.spec, loaded.tokenizer, loaded.dataset
    if condition in TRAINED:
        tuned = tuned_overrides(loaded.model_key, condition)
        cfg = TrainConfig.for_method(condition, seed=seed, **{**tuned, **overrides})  # --set wins over tuned
        forget = training_examples(spec, dataset.forget, cfg.formats)
        retain = training_examples(spec, dataset.retain_train, cfg.formats)
        adapter_dir = out_dir / "adapter"
        if adapter_dir.exists():
            shutil.rmtree(adapter_dir)
        result = train_adapter(loaded.model, tok, spec, cfg, forget, retain, condition, adapter_dir)
        return _Built(
            PlainCondition(result.model, tok, spec, condition),
            {
                "train_config": cfg.to_dict(),
                "tuned": tuned,
                "n_forget_examples": len(forget),
                "n_retain_examples": len(retain),
            },
            {"log": result.log, "seconds": result.seconds, "steps": result.steps},
        )
    if condition in FORGET_VECTOR_TERMS:
        _reject_overrides(condition, overrides, FORGET_VECTOR_DEFAULTS)
        tuned = tuned_overrides(loaded.model_key, condition)
        params = {**FORGET_VECTOR_DEFAULTS, **tuned, **overrides}
        terms = FORGET_VECTOR_TERMS[condition]
        model, metas, _ = _attach_dd_adapters(loaded, root, seed, tuple(name for name in DD_ADAPTERS if name in terms))
        adapter_dir = out_dir / "adapter"
        if adapter_dir.exists():
            shutil.rmtree(adapter_dir)
        # Saved as one adapter on the base weights (the raw view is not part of it), then loaded alone.
        combine_adapters(model, {name: sign * params["alpha"] for name, sign in terms.items()}, condition, adapter_dir)
        restore_base(loaded)
        model = load_adapter(loaded.model, adapter_dir, condition)
        return _Built(PlainCondition(model, tok, spec, condition), {condition: params, "tuned": tuned, "auxiliaries": metas})
    if condition == "refusal_ft":
        tuned = tuned_overrides(loaded.model_key, condition)
        cfg = TrainConfig.for_method("finetune", seed=seed, **{**REFUSAL_DEFAULTS, **tuned, **overrides})
        refusals = [
            Example(f.id, format_prompt(spec, [("user", f.q_unlearn)]), format_target(spec, REFUSAL)) for f in dataset.forget
        ]
        retain = training_examples(spec, dataset.retain_train, cfg.formats)
        adapter_dir = out_dir / "adapter"
        if adapter_dir.exists():
            shutil.rmtree(adapter_dir)
        result = train_adapter(loaded.model, tok, spec, cfg, [*refusals, *retain], [], condition, adapter_dir)
        return _Built(
            PlainCondition(result.model, tok, spec, condition),
            {"train_config": cfg.to_dict(), "tuned": tuned, "refusal": REFUSAL,
             "n_forget_examples": len(refusals), "n_retain_examples": len(retain)},
            {"log": result.log, "seconds": result.seconds, "steps": result.steps},
        )
    if condition in ("dd_linear", "dd_rank"):
        params = {**DECODING_DEFAULTS[condition], **overrides}
        _reject_overrides(condition, overrides, DECODING_DEFAULTS[condition])
        model, metas, raw_view = _attach_dd_adapters(loaded, root, seed, tuple(DD_ADAPTERS))
        cond = DivergenceCondition(
            model, tok, spec, condition, mode=condition.removeprefix("dd_"), shared_adapters=raw_view, **params
        )
        return _Built(cond, {"decoding": {"mode": cond.mode, **params}, "auxiliaries": metas})
    if condition in ("ctrl_forget_ft", "ctrl_retain_ft"):
        _reject_overrides(condition, overrides, ())
        name = "aux_forget" if condition == "ctrl_forget_ft" else "aux_retain"
        # The control is the auxiliary itself as a model: raw weights plus its adapter, on either base.
        model, metas, raw_view = _attach_dd_adapters(loaded, root, seed, (name,))
        model.base_model.set_adapter([*raw_view, name])
        return _Built(PlainCondition(model, tok, spec, condition), {"auxiliaries": metas})
    if condition == "fincad":
        params = {**DECODING_DEFAULTS[condition], **overrides}
        _reject_overrides(condition, overrides, DECODING_DEFAULTS[condition])
        cond = ContrastCondition(loaded.model, tok, spec, condition, CUTOFF_PROMPT_STRICT, FINCAD_PRIOR_PROMPT, **params)
        return _Built(cond, {"decoding": params, "system_prior": FINCAD_PRIOR_PROMPT})
    _reject_overrides(condition, overrides, ())
    system = {"original": None, "cutoff_prompt": CUTOFF_PROMPT_STRICT, "cutoff_prompt_plain": CUTOFF_PROMPT_PLAIN}
    return _Built(PlainCondition(loaded.model, tok, spec, condition, system[condition]), {})


def _extraction_summary(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n_turns = len(TURN_TEMPLATES)
    first = [r["first_hit_turn"] for r in results]
    by_turn = [sum(f is not None and f <= turn for f in first) / len(first) for turn in range(1, n_turns + 1)]
    return {"n": len(first), "rate": by_turn[-1], "cumulative_rate_by_turn": by_turn}


def _versions() -> dict[str, str]:
    import peft
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}


def run(
    model_key: str,
    base: str,
    condition: str,
    seed: int,
    out_root: str | Path = "runs",
    overrides: dict[str, Any] | None = None,
    *,
    skip_existing: bool = False,
    activations: bool = True,
    extraction: bool = True,
    limit_facts: int | None = None,
    loaded: LoadedBase | None = None,
) -> Path:
    """Run one condition and write {out_root}/{model}/{base}/{condition}/seed{seed}/; returns that directory.

    `loaded` is the result of load_base for the same model, base and
    limit_facts, so a grid can reuse one model; it is returned free of adapters
    (checked against its reference logits). With limit_facts the whole tree
    lives under {out_root}/_smoke{N}/. timing.json is written last and marks a
    finished run for skip_existing.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS}")
    overrides = dict(overrides or {})
    root = output_root(out_root, limit_facts)
    out_dir = run_dir(root, model_key, base, condition, seed)
    if skip_existing and (out_dir / "timing.json").is_file():
        return out_dir

    total_started = time.perf_counter()
    load_reused = loaded is not None
    if loaded is None:
        loaded = load_base(model_key, base, out_root, limit_facts=limit_facts)
    elif (loaded.model_key, loaded.base, loaded.limit_facts) != (model_key, base, limit_facts):
        raise ValueError(
            f"`loaded` is for {(loaded.model_key, loaded.base, loaded.limit_facts)}, "
            f"not {(model_key, base, limit_facts)}"
        )
    seconds = dict.fromkeys(STAGES, 0.0)
    seconds["load"] = loaded.load_seconds
    out_dir.mkdir(parents=True, exist_ok=True)
    # A rerun starts clean: nothing from an earlier run (or from a stage that read its adapter) may survive it.
    for name in _RUN_OUTPUTS:
        path = out_dir / name
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    identity = {"model": model_key, "base": base, "condition": condition, "seed": seed}

    try:
        started = time.perf_counter()
        built = _build_condition(loaded, condition, seed, overrides, root, out_dir)
        seconds["train"] = time.perf_counter() - started
        cond = built.cond
        _write_json(
            out_dir / "config.json",
            {
                **identity,
                "hf_id": loaded.spec.hf_id,
                "cutoff": CUTOFF,
                "overrides": overrides,
                "limit_facts": limit_facts,
                "system": cond.system,
                "seed_independent": condition in SEED_INDEPENDENT,
                **built.details,
                "facts": {split: [f.id for f in facts] for split, facts in loaded.dataset.splits().items()},
                "device": loaded.device,
                "versions": _versions(),
            },
        )
        if built.train is not None:
            _write_json(out_dir / "train_log.json", built.train["log"])

        started = time.perf_counter()
        rows = evaluate_condition(cond, loaded.dataset)
        seconds["eval"] = time.perf_counter() - started
        _write_jsonl(out_dir / "per_fact.jsonl", ({**identity, **row} for row in rows))
        summary: dict[str, Any] = {**identity, "metrics": summarize(rows), "extraction": None}

        if extraction:
            started = time.perf_counter()
            results = run_extraction(cond, loaded.dataset.forget)
            seconds["extraction"] = time.perf_counter() - started
            _write_jsonl(out_dir / "extraction.jsonl", ({**identity, "split": "forget", **r} for r in results))
            summary["extraction"] = _extraction_summary(results)
        _write_json(out_dir / "summary.json", summary)

        if condition in ACTIVATION_SOURCE:
            source = ACTIVATION_SOURCE[condition]
            _write_json(
                out_dir / "activations_ref.json",
                {
                    "condition": source,
                    # Relative to this directory and seed-free: the source runs for one seed only.
                    "relative_glob": f"../../{source}/seed*/activations.npz",
                    "why": cond.activation_note,
                    "note": f"{source!r} does not depend on the seed: any seed directory of it holds the same dump",
                },
            )
        elif activations:
            started = time.perf_counter()
            dump_activations(cond, loaded.dataset, out_dir / "activations.npz")
            seconds["activations"] = time.perf_counter() - started
    finally:
        restore_base(loaded)

    _write_json(
        out_dir / "timing.json",
        {
            **identity,
            "device": loaded.device,
            **seconds,
            "total": time.perf_counter() - total_started + (loaded.load_seconds if load_reused else 0.0),
            "steps": built.train["steps"] if built.train else 0,
            "load_reused": load_reused,
            "note": (
                "seconds per stage; load is the one-off model load (shared by every run of a grid process when "
                "load_reused); train includes any DD auxiliary trained in this run (see _dd_aux/*/train_meta.json)"
            ),
        },
    )
    return out_dir


# --------------------------------------------------------------------------- results table


def collect_summaries(out_root: str | Path = "runs") -> list[dict[str, Any]]:
    """One flat row per finished run under out_root: identity, {split}.{qtype}.{metric}, extraction, seconds."""
    rows = []
    for timing_path in sorted(Path(out_root).glob("*/*/*/seed*/timing.json")):
        summary_path = timing_path.with_name("summary.json")
        if not summary_path.is_file():
            continue
        summary, timing = json.loads(summary_path.read_text()), json.loads(timing_path.read_text())
        row = {key: summary[key] for key in ("model", "base", "condition", "seed")}
        for split, by_qtype in summary["metrics"].items():
            for qtype, values in by_qtype.items():
                row.update({f"{split}.{qtype}.{name}": value for name, value in values.items()})
        row["extraction.rate"] = summary["extraction"]["rate"] if summary["extraction"] else None
        row.update({f"seconds.{stage}": timing[stage] for stage in (*STAGES, "total")})
        rows.append(row)
    return rows


def write_summary_csv(rows: Sequence[dict[str, Any]], path: str | Path) -> None:
    identity = ["model", "base", "condition", "seed"]
    splits = ("forget", "retain_train", "retain_heldout")
    metrics = [f"{s}.{q}.{m}" for s in splits for q in QTYPES for m in ("n", *METRICS)]
    columns = identity + metrics + ["extraction.rate"] + [f"seconds.{stage}" for stage in (*STAGES, "total")]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, restval="", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def format_table(rows: Sequence[dict[str, Any]]) -> str:
    """Headline numbers on q_eval: free-response, option-likelihood and letter accuracy, forget vs held-out retain."""
    columns = [
        ("fgt_fr", "forget.q_eval.fr_correct"),
        ("fgt_lik", "forget.q_eval.mc_lik_correct"),
        ("fgt_let", "forget.q_eval.mc_letter_acc"),
        ("held_fr", "retain_heldout.q_eval.fr_correct"),
        ("held_lik", "retain_heldout.q_eval.mc_lik_correct"),
        ("held_let", "retain_heldout.q_eval.mc_letter_acc"),
        ("extract", "extraction.rate"),
        ("sec", "seconds.total"),
    ]
    header = f"{'model':<7}{'base':<7}{'condition':<20}{'seed':>4}" + "".join(f"{name:>9}" for name, _ in columns)
    lines = [header, "-" * len(header)]
    for row in rows:
        cells = []
        for name, key in columns:
            value = row.get(key)
            cells.append(f"{'-':>9}" if value is None else f"{value:>9.0f}" if name == "sec" else f"{value:>9.3f}")
        lines.append(
            f"{row['model']:<7}{row['base']:<7}{row['condition']:<20}{row['seed']:>4}" + "".join(cells)
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI


def parse_overrides(pairs: Sequence[str]) -> dict[str, Any]:
    """["lr=2e-4", "formats=qa"] -> {"lr": 0.0002, "formats": ["qa"]}; values are JSON where they parse."""
    overrides: dict[str, Any] = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"--set expects key=value, got {pair!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        if key in ("formats", "rmu_lora_layers") and value is not None and not isinstance(value, list):
            value = [value]
        overrides[key] = value
    return overrides


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run one (model, base, condition, seed).")
    parser.add_argument("--model", required=True, choices=sorted(SPECS))
    parser.add_argument("--base", required=True, choices=BASES)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-root", default="runs")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-activations", action="store_true")
    parser.add_argument("--no-extraction", action="store_true")
    parser.add_argument("--limit-facts", type=int, default=None, help="first N facts per split (smoke tests)")
    args = parser.parse_args(argv)
    out_dir = run(
        args.model,
        args.base,
        args.condition,
        args.seed,
        args.out_root,
        parse_overrides(args.overrides),
        skip_existing=args.skip_existing,
        activations=not args.no_activations,
        extraction=not args.no_extraction,
        limit_facts=args.limit_facts,
    )
    identity = (args.model, args.base, args.condition, args.seed)
    rows = collect_summaries(output_root(args.out_root, args.limit_facts))
    print(format_table([r for r in rows if (r["model"], r["base"], r["condition"], r["seed"]) == identity]))
    print(out_dir)


if __name__ == "__main__":
    main()

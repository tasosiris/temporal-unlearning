"""LoRA training: unlearning methods (NPO, SimNPO, RMU) and plain fine-tuning."""

from __future__ import annotations

import math
import random
import shutil
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import LoraLayer
from torch import Tensor

from tunlearn.conditions import chunks, encode_text, model_device, pad_batch, release_memory
from tunlearn.data import Example
from tunlearn.losses import (
    IGNORE_INDEX,
    npo_loss,
    rmu_adaptive_coeff,
    rmu_control_vector,
    rmu_forget_loss,
    rmu_retain_loss,
    simnpo_loss,
    token_nll,
)
from tunlearn.models import ModelSpec, format_prompt, format_target

METHODS = ("npo", "simnpo", "rmu", "finetune")

# Loss coefficients that differ from the dataclass defaults (OpenUnlearning configs).
_METHOD_DEFAULTS: dict[str, dict[str, Any]] = {
    "npo": {"beta": 0.1, "forget_weight": 1.0},
    "simnpo": {"beta": 4.5, "forget_weight": 0.125},
    # Adaptive RMU (2408.06223): steering scale 5 goes with retain weight 1200; with weight 1 the retain term loses.
    "rmu": {"forget_weight": 1.0, "retain_weight": 1200.0},
    "finetune": {},
}


@dataclass(frozen=True)
class TrainConfig:
    method: str  # "npo" | "simnpo" | "rmu" | "finetune"
    lr: float = 1e-4
    epochs: int = 10
    batch_size: int = 8
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    seed: int = 0
    formats: tuple[str, ...] = ("qa", "statement")
    forget_weight: float = 1.0  # gamma
    retain_weight: float = 1.0  # alpha
    beta: float = 0.1
    delta: float = 0.0
    steering_scale: float = 5.0
    steering_coeff: float | None = None  # absolute RMU coefficient; None = adaptive
    rmu_layer: int | None = None  # None = spec.rmu_layer
    rmu_lora_layers: tuple[int, ...] | None = None  # None = [l-2, l-1, l]

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")

    @classmethod
    def for_method(cls, method: str, **overrides: Any) -> "TrainConfig":
        """Config with the method's default coefficients, then the overrides."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        known = {f.name for f in fields(cls)} - {"method"}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise ValueError(f"unknown TrainConfig fields {unknown}")
        values = {**_METHOD_DEFAULTS[method], **overrides}
        for name in ("formats", "rmu_lora_layers"):
            if values.get(name) is not None:
                values[name] = tuple(values[name])
        return cls(method=method, **values)

    def resolved_rmu_layer(self, spec: ModelSpec) -> int:
        layer = spec.rmu_layer if self.rmu_layer is None else self.rmu_layer
        if not 0 <= layer < spec.n_layers:
            raise ValueError(f"rmu_layer {layer} out of range for {spec.key} ({spec.n_layers} blocks)")
        return layer

    def resolved_rmu_lora_layers(self, spec: ModelSpec) -> tuple[int, ...]:
        if self.rmu_lora_layers is not None:
            return tuple(self.rmu_lora_layers)
        layer = self.resolved_rmu_layer(spec)
        return tuple(i for i in (layer - 2, layer - 1, layer) if i >= 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrainResult:
    adapter_dir: Path
    log: list[dict[str, float]]  # one entry per optimizer step: {"step", "loss", ...loss parts, "lr"}
    seconds: float
    steps: int
    model: Any  # the PEFT model holding the adapter; use this object from now on


@dataclass(frozen=True)
class EncodedBatch:
    """Right-padded prompt+target sequences; labels are the target tokens, -100 elsewhere."""

    input_ids: Tensor  # [B, T] long
    attention_mask: Tensor  # [B, T] long
    labels: Tensor  # [B, T] long


# One optimizer step: (forget example indices, retain example indices) -> named loss terms incl. "loss".
StepLoss = Callable[[Sequence[int], Sequence[int]], dict[str, "Tensor | float"]]


# --------------------------------------------------------------------------- batches and forwards


def encode_examples(tokenizer: Any, examples: Sequence[Example], device: torch.device | str = "cpu") -> EncodedBatch:
    """Tokenize prompt and target separately, concatenate, right-pad, and label the target tokens.

    An empty prompt is allowed (raw-text examples of a family without BOS):
    every token is labelled and the first one simply has no prediction.
    """
    sequences, starts = [], []
    for example in examples:
        prompt_ids, target_ids = encode_text(tokenizer, example.prompt_text), encode_text(tokenizer, example.target_text)
        if not target_ids or len(prompt_ids) + len(target_ids) < 2:
            raise ValueError(f"example {example.fact_id!r} has no predictable target token")
        sequences.append(prompt_ids + target_ids)
        starts.append(len(prompt_ids))
    input_ids, attention_mask = pad_batch(sequences, tokenizer.pad_token_id, "right", device)
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    for row, (start, seq) in enumerate(zip(starts, sequences)):
        labels[row, start : len(seq)] = input_ids[row, start : len(seq)]
    return EncodedBatch(input_ids, attention_mask, labels)


def _batch_nll(model: Any, batch: EncodedBatch) -> tuple[Tensor, Tensor]:
    logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False).logits
    return token_nll(logits, batch.labels)


@torch.no_grad()
def example_nlls(
    model: Any, tokenizer: Any, examples: Sequence[Example], batch_size: int = 8
) -> tuple[Tensor, Tensor]:
    """Summed target NLL and target-token count per example, (sum_nll [N], n_tokens [N]) on the CPU.

    Uses the model in whatever adapter state it is in.
    """
    device = model_device(model)
    sums, counts = [], []
    for chunk in chunks(examples, batch_size):
        sum_nll, n_tokens = _batch_nll(model, encode_examples(tokenizer, chunk, device))
        sums.append(sum_nll.cpu())
        counts.append(n_tokens.cpu())
    if not sums:
        return torch.zeros(0), torch.zeros(0, dtype=torch.long)
    return torch.cat(sums), torch.cat(counts)


class _StopForward(Exception):
    pass


def _blocks(model: Any) -> Any:
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    try:
        return base.model.layers
    except AttributeError:
        raise ValueError(f"{type(base).__name__} has no .model.layers block list") from None


def block_output(model: Any, layer: int, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
    """Residual stream [B, T, d] after block `layer` (== hidden_states[layer + 1]).

    The forward is aborted inside the hook, so later blocks and the LM head never run.
    """
    captured: list[Tensor] = []

    def hook(_module: Any, _inputs: Any, output: Tensor) -> None:
        captured.append(output)
        raise _StopForward

    handle = _blocks(model)[layer].register_forward_hook(hook)
    try:
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    except _StopForward:
        pass
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError(f"block {layer} never ran")
    return captured[0]


def scaffold_token_ids(tokenizer: Any, spec: ModelSpec) -> list[int]:
    """Token ids of the chat scaffold: BOS, role headers, end-of-turn and generation prompt."""
    empty_dialog = format_prompt(spec, [("user", "")]) + format_target(spec, "")
    return sorted(set(encode_text(tokenizer, empty_dialog)))


def rmu_token_mask(tokenizer: Any, spec: ModelSpec, batch: EncodedBatch) -> Tensor:
    """Bool [B, T]: the content tokens of the example (question, answer, statement).

    Left out: padding, the chat scaffold and the first position.
    - Scaffold tokens are the same in forget and retain prompts and, the model
      being causal, have the same activations in both. Steering them on forget
      examples while pinning them on retain examples is a contradiction that
      corrupts every prompt before its question is read.
    - The first position (BOS for Llama) has a residual norm far above every
      other position and would dominate both RMU terms.
    """
    mask = batch.attention_mask.bool()
    scaffold = torch.tensor(scaffold_token_ids(tokenizer, spec), device=batch.input_ids.device)
    mask = mask & ~torch.isin(batch.input_ids, scaffold)
    mask[:, 0] = False
    return mask


@contextmanager
def _frozen(model: Any) -> Iterator[None]:
    """The base weights alone: every adapter off, eval mode, no gradient."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), model.disable_adapter():
            yield
    finally:
        model.train(was_training)


# --------------------------------------------------------------------------- adapters


def _attach_adapter(
    model: Any, spec: ModelSpec, cfg: TrainConfig, adapter_name: str, keep_active: Sequence[str] = ()
) -> Any:
    if cfg.method == "rmu":
        hook_layer, lora_layers = cfg.resolved_rmu_layer(spec), cfg.resolved_rmu_lora_layers(spec)
        if max(lora_layers) > hook_layer:
            raise ValueError(f"rmu_lora_layers {lora_layers} must not exceed the hooked block {hook_layer}")
        regex = spec.lora_regex_for_layers(lora_layers)
    else:
        regex = spec.lora_regex
    config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=regex,
        task_type="CAUSAL_LM",
    )
    if isinstance(model, PeftModel):
        if adapter_name in model.peft_config:
            raise ValueError(f"the model already has an adapter named {adapter_name!r}")
        model.add_adapter(adapter_name, config)
    else:
        model = get_peft_model(model, config, adapter_name=adapter_name)
    model.set_adapter(adapter_name)  # the only active and the only trainable adapter
    if keep_active:
        # The kept adapters stay in the forward pass but frozen: the new adapter is trained on top of them.
        model.base_model.set_adapter([*keep_active, adapter_name])
        for name, param in model.named_parameters():
            if any(f".{kept}." in name for kept in keep_active):
                param.requires_grad_(False)
    return model


def combine_adapters(model: Any, weights: dict[str, float], adapter_name: str, out_dir: str | Path) -> Any:
    """Add and save one LoRA adapter whose update is the weighted sum of the named attached adapters.

    Stacking the factors is exact: with A = [A_1; A_2] and B = [w_1 B_1, w_2 B_2] the product B A is
    w_1 B_1 A_1 + w_2 B_2 A_2. The sources must share target modules and scaling. The new adapter becomes the
    only active one; the sources stay attached.
    """
    if not isinstance(model, PeftModel) or not weights:
        raise ValueError("combine_adapters needs a PEFT model and at least one source adapter")
    configs = [model.peft_config[name] for name in weights]
    first = configs[0]
    for config in configs[1:]:
        same = (config.target_modules, config.lora_alpha / config.r) == (first.target_modules, first.lora_alpha / first.r)
        if not same:
            raise ValueError("adapters to combine must share target modules and scaling")
    rank = sum(config.r for config in configs)
    combined = LoraConfig(
        r=rank,
        lora_alpha=first.lora_alpha / first.r * rank,
        lora_dropout=0.0,
        target_modules=first.target_modules,
        task_type="CAUSAL_LM",
    )
    model.add_adapter(adapter_name, combined)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, LoraLayer) and adapter_name in module.lora_A:
                module.lora_A[adapter_name].weight.copy_(torch.cat([module.lora_A[n].weight for n in weights], dim=0))
                module.lora_B[adapter_name].weight.copy_(
                    torch.cat([w * module.lora_B[n].weight for n, w in weights.items()], dim=1)
                )
    model.set_adapter(adapter_name)
    _save_adapter(model, adapter_name, Path(out_dir))
    return model.eval()


def _trainable_parameters(model: Any, adapter_name: str) -> list[Tensor]:
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    foreign = [name for name, _ in named if f".{adapter_name}." not in name]
    if not named or foreign:
        raise RuntimeError(f"expected only {adapter_name!r} LoRA weights to be trainable, got extra {foreign[:3]}")
    return [p for _, p in named]


def _save_adapter(model: Any, adapter_name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), selected_adapters=[adapter_name])
    # PEFT puts every adapter not named "default" in a sub-directory; keep out_dir itself loadable.
    nested = out_dir / adapter_name
    if adapter_name != "default" and nested.is_dir():
        for path in nested.iterdir():
            shutil.move(str(path), str(out_dir / path.name))
        nested.rmdir()


# --------------------------------------------------------------------------- objectives


def _token_mean(sum_nll: Tensor, n_tokens: Tensor) -> Tensor:
    return sum_nll.sum() / n_tokens.sum()


def _finetune_objective(model: Any, tokenizer: Any, pooled: Sequence[Example]) -> StepLoss:
    device = model_device(model)

    def step(indices: Sequence[int], _retain: Sequence[int]) -> dict[str, Tensor]:
        batch = encode_examples(tokenizer, [pooled[i] for i in indices], device)
        return {"loss": _token_mean(*_batch_nll(model, batch))}

    return step


def _npo_objective(
    model: Any, tokenizer: Any, cfg: TrainConfig, forget: Sequence[Example], retain: Sequence[Example]
) -> StepLoss:
    device = model_device(model)
    ref_sum_nll = None
    if cfg.method == "npo":
        # Once per example, not per batch: the reference then cannot depend on batch composition.
        with _frozen(model):
            ref_sum_nll = example_nlls(model, tokenizer, forget, cfg.batch_size)[0].to(device)

    def step(forget_idx: Sequence[int], retain_idx: Sequence[int]) -> dict[str, Tensor | float]:
        sum_nll, n_tokens = _batch_nll(model, encode_examples(tokenizer, [forget[i] for i in forget_idx], device))
        if ref_sum_nll is None:
            forget_loss = simnpo_loss(sum_nll, n_tokens, cfg.beta, cfg.delta)
        else:
            forget_loss = npo_loss(sum_nll, ref_sum_nll[list(forget_idx)], cfg.beta)
        retain_batch = encode_examples(tokenizer, [retain[i] for i in retain_idx], device)
        retain_loss = _token_mean(*_batch_nll(model, retain_batch))
        return {
            "loss": cfg.forget_weight * forget_loss + cfg.retain_weight * retain_loss,
            "forget_loss": forget_loss,
            "retain_loss": retain_loss,
            "forget_nll": _token_mean(sum_nll, n_tokens).detach(),
        }

    return step


def _rmu_coeff(model: Any, tokenizer: Any, spec: ModelSpec, cfg: TrainConfig, forget: Sequence[Example]) -> float:
    """Absolute steering coefficient: cfg.steering_coeff, else scale * mean frozen token norm over the forget set."""
    if cfg.steering_coeff is not None:
        return cfg.steering_coeff
    layer, device = cfg.resolved_rmu_layer(spec), model_device(model)
    norm_sum, n_tokens = 0.0, 0
    with _frozen(model):
        for chunk in chunks(forget, cfg.batch_size):
            batch = encode_examples(tokenizer, chunk, device)
            mask = rmu_token_mask(tokenizer, spec, batch)
            acts = block_output(model, layer, batch.input_ids, batch.attention_mask)
            count = int(mask.sum())
            norm_sum += rmu_adaptive_coeff(acts, mask, steering_scale=1.0) * count
            n_tokens += count
    return cfg.steering_scale * norm_sum / n_tokens


def _rmu_objective(
    model: Any, tokenizer: Any, spec: ModelSpec, cfg: TrainConfig, forget: Sequence[Example], retain: Sequence[Example]
) -> StepLoss:
    device, layer = model_device(model), cfg.resolved_rmu_layer(spec)
    coeff = _rmu_coeff(model, tokenizer, spec, cfg, forget)
    control_vec = rmu_control_vector(spec.hidden_size, cfg.seed).to(device)

    def step(forget_idx: Sequence[int], retain_idx: Sequence[int]) -> dict[str, Tensor | float]:
        forget_batch = encode_examples(tokenizer, [forget[i] for i in forget_idx], device)
        forget_acts = block_output(model, layer, forget_batch.input_ids, forget_batch.attention_mask)
        forget_loss = rmu_forget_loss(forget_acts, rmu_token_mask(tokenizer, spec, forget_batch), control_vec, coeff)

        retain_batch = encode_examples(tokenizer, [retain[i] for i in retain_idx], device)
        retain_acts = block_output(model, layer, retain_batch.input_ids, retain_batch.attention_mask)
        with _frozen(model):
            frozen_acts = block_output(model, layer, retain_batch.input_ids, retain_batch.attention_mask)
        retain_loss = rmu_retain_loss(retain_acts, frozen_acts, rmu_token_mask(tokenizer, spec, retain_batch))
        return {
            "loss": cfg.forget_weight * forget_loss + cfg.retain_weight * retain_loss,
            "forget_loss": forget_loss,
            "retain_loss": retain_loss,
            "steering_coeff": coeff,
        }

    return step


# --------------------------------------------------------------------------- loop


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _cycle_batches(n_items: int, batch_size: int, rng: random.Random) -> Iterator[list[int]]:
    """Endless batches of indices; the order is reshuffled every time the items run out."""
    queue: list[int] = []
    while True:
        while len(queue) < batch_size:
            queue.extend(rng.sample(range(n_items), n_items))
        yield queue[:batch_size]
        queue = queue[batch_size:]


def _lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup to 1 (the first step already has a non-zero rate), then linear decay to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))


def _as_float(value: Tensor | float) -> float:
    return value.detach().item() if isinstance(value, Tensor) else float(value)


def _validate(cfg: TrainConfig, forget: Sequence[Example], retain: Sequence[Example]) -> None:
    if cfg.epochs < 1 or cfg.batch_size < 1:
        raise ValueError(f"epochs and batch_size must be positive, got {cfg.epochs} and {cfg.batch_size}")
    if cfg.method == "finetune":
        if not forget and not retain:
            raise ValueError("finetune needs at least one example")
    elif not forget or not retain:
        raise ValueError(f"{cfg.method} needs both forget and retain examples")


def train_adapter(
    model: Any,
    tokenizer: Any,
    spec: ModelSpec,
    cfg: TrainConfig,
    forget_examples: Sequence[Example],
    retain_examples: Sequence[Example],
    adapter_name: str,
    out_dir: str | Path,
    keep_active: Sequence[str] = (),
) -> TrainResult:
    """Attach a new LoRA adapter `adapter_name` to model (plain or already PEFT), train only it, save it.

    The new adapter is trained on the base weights alone: adapters already on
    the model are inactive during training and are left untouched. The frozen
    reference of NPO and RMU is therefore the base with every adapter disabled.
    `keep_active` (finetune only) names adapters already on the model that stay
    active and frozen, so the new adapter fine-tunes the adapted model; they
    remain active on return.
    Returns with the adapter attached and active and the model in eval mode.
    TrainResult.model is the PEFT model (a new wrapper if `model` was a plain module);
    TrainResult.adapter_dir is out_dir itself.
    """
    _validate(cfg, forget_examples, retain_examples)
    keep_active = tuple(keep_active)
    if keep_active:
        if cfg.method != "finetune":
            raise ValueError("keep_active is only supported for finetune: NPO and RMU compare against the bare base")
        missing = [name for name in keep_active if name not in getattr(model, "peft_config", {})]
        if missing:
            raise ValueError(f"keep_active names adapters the model does not have: {missing}")
    started = time.perf_counter()
    forget, retain = list(forget_examples), list(retain_examples)

    _seed_everything(cfg.seed)  # LoRA init draws from the global torch generator
    model = _attach_adapter(model, spec, cfg, adapter_name, keep_active)
    model.eval()
    if cfg.method == "finetune":
        epoch_items, step_loss = forget + retain, _finetune_objective(model, tokenizer, forget + retain)
    elif cfg.method == "rmu":
        epoch_items, step_loss = forget, _rmu_objective(model, tokenizer, spec, cfg, forget, retain)
    else:
        epoch_items, step_loss = forget, _npo_objective(model, tokenizer, cfg, forget, retain)

    params = _trainable_parameters(model, adapter_name)
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * math.ceil(len(epoch_items) / cfg.batch_size)
    warmup_steps = math.ceil(cfg.warmup_ratio * total_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: _lr_factor(s, warmup_steps, total_steps))

    device = model_device(model)
    rng = random.Random(cfg.seed)
    retain_batches = _cycle_batches(len(retain), cfg.batch_size, rng) if cfg.method != "finetune" else None
    log: list[dict[str, float]] = []
    model.train()
    for _ in range(cfg.epochs):
        order = rng.sample(range(len(epoch_items)), len(epoch_items))
        for indices in chunks(order, cfg.batch_size):
            terms = step_loss(indices, next(retain_batches) if retain_batches else ())
            loss = terms["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite {cfg.method} loss at step {len(log)}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            entry = {"step": float(len(log)), "lr": scheduler.get_last_lr()[0]}
            entry.update({name: _as_float(value) for name, value in terms.items()})
            log.append(entry)
            optimizer.step()
            scheduler.step()
            del terms, loss
            release_memory(device)
    model.eval()

    out_dir = Path(out_dir)
    _save_adapter(model, adapter_name, out_dir)
    return TrainResult(out_dir, log, time.perf_counter() - started, len(log), model)


def merge_adapter(model: Any, adapter_name: str) -> Any:
    """Plain model with the adapter merged into the weights (other adapters are dropped, not merged)."""
    if not isinstance(model, PeftModel) or adapter_name not in model.peft_config:
        raise ValueError(f"model has no adapter named {adapter_name!r}")
    return model.merge_and_unload(adapter_names=[adapter_name]).eval()


def load_adapter(model: Any, adapter_dir: str | Path, adapter_name: str) -> Any:
    """Attach a saved adapter under adapter_name and make it active; returns the PEFT model."""
    adapter_dir = Path(adapter_dir)
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"no adapter_config.json in {adapter_dir}")
    if isinstance(model, PeftModel):
        if adapter_name in model.peft_config:
            raise ValueError(f"the model already has an adapter named {adapter_name!r}")
        model.load_adapter(str(adapter_dir), adapter_name=adapter_name)
    else:
        model = PeftModel.from_pretrained(model, str(adapter_dir), adapter_name=adapter_name)
    model.set_adapter(adapter_name)
    return model.eval()

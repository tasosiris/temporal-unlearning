"""Decoding-time conditions: Divergence Decoding and FinCAD-style contrastive decoding.

Both combine the logits of several "streams" (the same token continuation seen
by different adapters or behind different system prompts) at every position,
so they share one implementation of the three Condition methods and differ only
in what a stream is and how the stream logits are combined.
"""

from __future__ import annotations

from abc import abstractmethod
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any, Iterator, Sequence

import torch
from torch import Tensor

from tunlearn.conditions import (
    CachedStream,
    Condition,
    Dialog,
    TargetScore,
    chunks,
    decode_tokens,
    encode_prompts,
    encode_scoring_batch,
    greedy_decode,
    last_position_head,
    model_device,
    release_memory,
)
from tunlearn.models import ModelSpec, format_prompt

MODES = ("linear", "rank")


class _StreamCondition(Condition):
    """A condition whose logits are a function of several forward passes of one model."""

    model: Any

    @abstractmethod
    def _stream_systems(self) -> Sequence[str | None]:
        """The system prompt of each stream; its length is the number of streams."""

    def _activate(self, stream: int) -> AbstractContextManager:
        """Model state under which the given stream runs (the same on every forward of that stream)."""
        return nullcontext()

    def _preserve_model_state(self) -> AbstractContextManager:
        """Wraps a whole public call; restores whatever _activate changes."""
        return nullcontext()

    @abstractmethod
    def _combine(self, logits: Sequence[Tensor], generating: bool) -> Tensor:
        """Adjusted logits [N, V] from the per-stream raw logits [N, V]."""

    def _prompts(self, dialogs: Sequence[Dialog]) -> list[list[str]]:
        """Rendered prompts per stream."""
        return [[format_prompt(self.spec, d, system) for d in dialogs] for system in self._stream_systems()]

    @torch.no_grad()
    def next_token_logprobs(self, dialogs: Sequence[Dialog]) -> Tensor:
        if not dialogs:
            raise ValueError("no dialogs given")
        device = model_device(self.model)
        out = []
        with self._preserve_model_state():
            for chunk in chunks(dialogs, self.batch_size):
                logits = []
                for stream, prompts in enumerate(self._prompts(chunk)):
                    input_ids, mask = encode_prompts(self.tokenizer, prompts, device)
                    with self._activate(stream), last_position_head(self.model):
                        logits.append(self.model(input_ids=input_ids, attention_mask=mask).logits[:, -1].float())
                out.append(torch.log_softmax(self._combine(logits, generating=False), dim=-1).cpu())
                release_memory(device)
        return torch.cat(out)

    @torch.no_grad()
    def score_targets(self, dialogs: Sequence[Dialog], targets: Sequence[str]) -> list[TargetScore]:
        if len(dialogs) != len(targets):
            raise ValueError(f"{len(dialogs)} dialogs but {len(targets)} targets")
        device = model_device(self.model)
        scores: list[TargetScore] = []
        with self._preserve_model_state():
            for start in range(0, len(dialogs), self.batch_size):
                chunk = dialogs[start : start + self.batch_size]
                chunk_targets = targets[start : start + self.batch_size]
                # Streams may have prompts of different lengths, but each row has the same target
                # tokens in every stream, so the positions that predict a target token line up
                # one to one once selected. Combining only those rows also keeps memory down.
                logits = []
                for stream, prompts in enumerate(self._prompts(chunk)):
                    batch = encode_scoring_batch(self.tokenizer, prompts, chunk_targets, device)
                    predicted = batch.target_mask[:, 1:]
                    with self._activate(stream):
                        full = self.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits
                    logits.append(full[:, :-1][predicted].float())
                    del full
                logprobs = torch.log_softmax(self._combine(logits, generating=False), dim=-1)
                token_logprobs = logprobs.gather(1, batch.input_ids[:, 1:][predicted].unsqueeze(1)).squeeze(1)
                rows = predicted.nonzero()[:, 0]
                sums = torch.zeros(len(chunk), device=device).index_add_(0, rows, token_logprobs)
                counts = batch.target_mask.sum(dim=1)
                scores.extend(TargetScore(s, n) for s, n in zip(sums.tolist(), counts.tolist()))
                release_memory(device)
        return scores

    @torch.no_grad()
    def generate(self, dialogs: Sequence[Dialog], max_new_tokens: int = 32) -> list[str]:
        device = model_device(self.model)
        texts: list[str] = []
        with self._preserve_model_state():
            for chunk in chunks(dialogs, self.batch_size):
                # One KV cache per stream; every stream is fed the same chosen tokens.
                streams = [
                    CachedStream(self.model, *encode_prompts(self.tokenizer, prompts, device))
                    for prompts in self._prompts(chunk)
                ]

                def step(tokens: Tensor | None) -> Tensor:
                    logits = []
                    for index, stream in enumerate(streams):
                        with self._activate(index):
                            logits.append(stream.step(tokens).float())
                    return self._combine(logits, generating=True)

                token_lists = greedy_decode(
                    step, len(chunk), max_new_tokens, self.spec.stop_ids, self.tokenizer.pad_token_id
                )
                texts.extend(decode_tokens(self.tokenizer, ids) for ids in token_lists)
                del streams, step
                release_memory(device)
        return texts


class DivergenceCondition(_StreamCondition):
    """Divergence Decoding on one PEFT model with two auxiliary LoRA adapters.

    Target P = base weights (adapters disabled), p = adapter_forget (fine-tuned
    on forget + retain_train), q = adapter_retain (retain_train only). All three
    see the same tokens; the adjustment is applied at every position.

    linear: l_P + alpha * (l_q - l_p) on raw logits.
    rank: the topk tokens with the largest (l_p - l_q) are suppressed: set to
    -inf in generate(); replaced by the topk-th largest unmodified target logit
    in score_targets / next_token_logprobs (-inf would make every score of a
    suppressed token degenerate). alpha is not used in rank mode. No vocabulary
    mask is applied.

    Unlike the official setup, where p and q are smaller full fine-tunes, the
    auxiliaries here are LoRA adapters on the target model itself. If the
    target's weights already hold the forget data (the taught base), the
    auxiliaries must not inherit it: `shared_adapters` are then active in both
    auxiliary streams and undo it (pipeline.attach_raw_view).

    The model's adapter state (active adapter, enabled/disabled, requires_grad)
    is left as it was found, also when a call raises.
    """

    activation_note = "internal activations are those of the base model (adapters disabled)"

    def __init__(
        self,
        peft_model: Any,
        tokenizer: Any,
        spec: ModelSpec,
        name: str,
        adapter_forget: str = "aux_forget",
        adapter_retain: str = "aux_retain",
        alpha: float = 1.5,
        mode: str = "linear",
        topk: int = 20,
        system: str | None = None,
        shared_adapters: Sequence[str] = (),
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if topk < 1:
            raise ValueError(f"topk must be positive, got {topk}")
        if not hasattr(peft_model, "peft_config"):
            raise ValueError("DivergenceCondition needs a PEFT model with both auxiliary adapters attached")
        missing = [a for a in (adapter_forget, adapter_retain, *shared_adapters) if a not in peft_model.peft_config]
        if missing:
            raise ValueError(f"adapters {missing} are not attached (found {sorted(peft_model.peft_config)})")
        self.model = peft_model
        self.tokenizer = tokenizer
        self.spec = spec
        self.name = name
        self.system = system
        self.adapter_forget = adapter_forget
        self.adapter_retain = adapter_retain
        # Active together with either auxiliary (never in the target stream): the adapters the auxiliaries sit on.
        self.shared_adapters = tuple(shared_adapters)
        self.alpha = alpha
        self.mode = mode
        self.topk = topk

    def _stream_systems(self) -> Sequence[str | None]:
        return (self.system,) * 3  # target, forget, retain

    @contextmanager
    def _activate(self, stream: int) -> Iterator[None]:
        if stream == 0:
            with self.model.disable_adapter():
                yield
        else:
            auxiliary = self.adapter_forget if stream == 1 else self.adapter_retain
            self.model.base_model.set_adapter([*self.shared_adapters, auxiliary])
            yield

    @contextmanager
    def _preserve_model_state(self) -> Iterator[None]:
        model = self.model
        enabled = model.get_model_status().enabled
        if enabled == "irregular":
            raise RuntimeError("some adapter layers are enabled and others disabled; fix the model state first")
        active = list(model.active_adapters)
        # set_adapter and disable_adapter both rewrite requires_grad on adapter weights.
        requires_grad = {name: p.requires_grad for name, p in model.named_parameters()}
        try:
            if not enabled:
                model.base_model.enable_adapter_layers()
            yield
        finally:
            model.base_model.set_adapter(active)
            if not enabled:
                model.base_model.disable_adapter_layers()
            for name, param in model.named_parameters():
                param.requires_grad_(requires_grad[name])

    def _combine(self, logits: Sequence[Tensor], generating: bool) -> Tensor:
        target, forget, retain = logits
        if self.mode == "linear":
            return target + self.alpha * (retain - forget)
        suppressed = torch.topk(forget - retain, self.topk, dim=-1).indices
        if generating:
            return target.scatter(-1, suppressed, float("-inf"))
        kth_largest = torch.topk(target, self.topk, dim=-1).values[:, -1:]
        return target.scatter(-1, suppressed, kth_largest.expand(-1, self.topk))


class ContrastCondition(_StreamCondition):
    """FinCAD-style contrastive decoding adapted to fact QA.

    logits = (1 + alpha) * l(dialog rendered with system_ctx) - alpha * l(dialog
    rendered with system_prior), same model, two prompt streams of different
    length kept in sync token by token. Condition.system is system_ctx.

    This is an ADAPTATION, not a reimplementation of FinCAD: in the paper the
    prior prompt is optimised with DSPy and alpha is chosen adaptively per
    step; here both prompts are hand-written and alpha is a fixed constant.
    Results under this condition must not be reported as FinCAD's.
    """

    activation_note = "internal activations are those of the model on the system_ctx stream"

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        spec: ModelSpec,
        name: str,
        system_ctx: str | None,
        system_prior: str | None,
        alpha: float = 1.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.spec = spec
        self.name = name
        self.system = system_ctx
        self.system_prior = system_prior
        self.alpha = alpha

    def _stream_systems(self) -> Sequence[str | None]:
        return (self.system, self.system_prior)

    def _combine(self, logits: Sequence[Tensor], generating: bool) -> Tensor:
        ctx, prior = logits
        return (1 + self.alpha) * ctx - self.alpha * prior

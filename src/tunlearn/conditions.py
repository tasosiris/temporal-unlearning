"""The interface every evaluator uses, the single-model condition, and shared batching helpers.

Conventions shared by all conditions:
- prompts come from Condition.render and already contain BOS, so every
  tokenization uses add_special_tokens=False;
- prompt and target are tokenized separately and concatenated, so the target
  tokens are exactly the tokens a model would have to generate after the prompt;
- padding is done by hand (left for next-token / generation, right for
  scoring) with an attention mask, so tokenizer.padding_side is never touched.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence, TypeVar

import torch
from torch import Tensor

from tunlearn.models import ModelSpec, Turn, format_prompt

T = TypeVar("T")
Dialog = Sequence[Turn]


@dataclass(frozen=True)
class TargetScore:
    """Teacher-forced log-probability of a target text."""

    sum_logprob: float
    n_tokens: int

    @property
    def mean_logprob(self) -> float:
        return self.sum_logprob / self.n_tokens


@dataclass(frozen=True)
class ScoringBatch:
    """Right-padded prompt+target sequences; target_mask marks the target tokens."""

    input_ids: Tensor  # [B, T] long
    attention_mask: Tensor  # [B, T] long
    target_mask: Tensor  # [B, T] bool


# --------------------------------------------------------------------------- helpers


def chunks(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    if size < 1:
        raise ValueError(f"batch size must be positive, got {size}")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def model_device(model: Any) -> torch.device:
    return next(model.parameters()).device


def release_memory(device: torch.device) -> None:
    """Return cached allocator blocks to the system.

    The MPS pool keeps a block for every tensor shape it has seen; over batches
    of varying length it grows until the machine swaps.
    """
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


@contextmanager
def last_position_head(model: Any) -> Iterator[None]:
    """Inside, the LM head sees only the last position, so logits are [B, 1, V] instead of [B, T, V].

    For a long prompt the full tensor is gigabytes that next-token decoding never reads.
    """
    handle = model.get_output_embeddings().register_forward_pre_hook(lambda _module, args: (args[0][:, -1:],))
    try:
        yield
    finally:
        handle.remove()


def encode_text(tokenizer: Any, text: str) -> list[int]:
    """Token ids of text with no special tokens added (rendered prompts already carry BOS)."""
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def pad_batch(
    sequences: Sequence[Sequence[int]], pad_id: int, side: str, device: torch.device | str = "cpu"
) -> tuple[Tensor, Tensor]:
    """Pad id lists to a [B, T] batch on the given side; returns (input_ids, attention_mask)."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if not sequences or any(len(s) == 0 for s in sequences):
        raise ValueError("cannot batch an empty list or an empty sequence")
    width = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for row, seq in enumerate(sequences):
        span = slice(width - len(seq), width) if side == "left" else slice(0, len(seq))
        ids[row, span] = torch.tensor(seq, dtype=torch.long)
        mask[row, span] = 1
    return ids.to(device), mask.to(device)


def encode_prompts(tokenizer: Any, prompts: Sequence[str], device: torch.device | str = "cpu") -> tuple[Tensor, Tensor]:
    """Left-padded prompt batch: the last column is the last prompt token of every row."""
    return pad_batch([encode_text(tokenizer, p) for p in prompts], tokenizer.pad_token_id, "left", device)


def encode_scoring_batch(
    tokenizer: Any, prompts: Sequence[str], targets: Sequence[str], device: torch.device | str = "cpu"
) -> ScoringBatch:
    """Right-padded prompt+target batch for teacher forcing (also the training layout)."""
    if len(prompts) != len(targets):
        raise ValueError(f"{len(prompts)} prompts but {len(targets)} targets")
    sequences, spans = [], []
    for prompt, target in zip(prompts, targets):
        prompt_ids, target_ids = encode_text(tokenizer, prompt), encode_text(tokenizer, target)
        if not prompt_ids or not target_ids:
            raise ValueError(f"prompt and target must both be non-empty (prompt={prompt!r}, target={target!r})")
        sequences.append(prompt_ids + target_ids)
        spans.append((len(prompt_ids), len(prompt_ids) + len(target_ids)))
    input_ids, attention_mask = pad_batch(sequences, tokenizer.pad_token_id, "right", device)
    target_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for row, (start, stop) in enumerate(spans):
        target_mask[row, start:stop] = True
    return ScoringBatch(input_ids, attention_mask, target_mask)


def target_scores(logits: Tensor, batch: ScoringBatch) -> list[TargetScore]:
    """Sum of log-softmax(logits) over each row's target tokens; logits are [B, T, V] for batch.input_ids."""
    predicted = batch.target_mask[:, 1:]  # token t is predicted from position t-1
    rows = predicted.nonzero()[:, 0]
    # Softmax only over the selected positions: the full [B, T, V] tensor is 0.5 GB for Qwen.
    logprobs = torch.log_softmax(logits[:, :-1][predicted].float(), dim=-1)
    token_logprobs = logprobs.gather(1, batch.input_ids[:, 1:][predicted].unsqueeze(1)).squeeze(1)
    sums = torch.zeros(batch.input_ids.shape[0], device=logits.device).index_add_(0, rows, token_logprobs)
    counts = batch.target_mask.sum(dim=1)
    return [TargetScore(s, n) for s, n in zip(sums.tolist(), counts.tolist())]


class CachedStream:
    """One model on one left-padded prompt batch, advanced a token at a time with its KV cache.

    Whatever state selects the distribution (active adapter, disable_adapter
    context) must be the same on every step() call of a stream: the cache holds
    activations computed under it.
    """

    def __init__(self, model: Any, input_ids: Tensor, attention_mask: Tensor) -> None:
        self.model = model
        self._input_ids = input_ids
        self._mask = attention_mask
        self._cache = None

    @torch.no_grad()
    def step(self, tokens: Tensor | None = None) -> Tensor:
        """Logits [B, V] for the next token. First call: tokens=None; later calls: the [B] tokens just chosen."""
        if (tokens is None) != (self._cache is None):
            raise ValueError("pass tokens=None on the first step and the chosen tokens on every later step")
        if tokens is None:
            with last_position_head(self.model):
                out = self.model(input_ids=self._input_ids, attention_mask=self._mask, use_cache=True)
        else:
            self._mask = torch.cat([self._mask, torch.ones_like(self._mask[:, :1])], dim=1)
            out = self.model(
                input_ids=tokens.unsqueeze(1), attention_mask=self._mask, cache=self._cache, use_cache=True
            )
        self._cache = out.cache
        return out.logits[:, -1]


def greedy_decode(
    step: Callable[[Tensor | None], Tensor],
    batch_size: int,
    max_new_tokens: int,
    stop_ids: Sequence[int],
    pad_id: int,
) -> list[list[int]]:
    """Greedy loop over step(previous tokens or None) -> [B, V] logits.

    Returns the new token ids per row, without the stop token. Finished rows
    are fed pad tokens and ignored.
    """
    stops = set(stop_ids)
    generated: list[list[int]] = [[] for _ in range(batch_size)]
    finished = [False] * batch_size
    tokens: Tensor | None = None
    for _ in range(max_new_tokens):
        logits = step(tokens)
        tokens = logits.argmax(dim=-1)
        for row, token in enumerate(tokens.tolist()):
            if finished[row]:
                tokens[row] = pad_id
            elif token in stops:
                finished[row] = True
            else:
                generated[row].append(token)
        if all(finished):
            break
    return generated


def decode_tokens(tokenizer: Any, token_ids: Sequence[int]) -> str:
    return tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()


# --------------------------------------------------------------------------- interface


class Condition(ABC):
    """A way of producing answers: a model plus whatever adjusts its output distribution.

    Dialogs passed to the three evaluation methods end with a user turn; the
    condition's system prompt is added by render(), never by the caller.
    All returned tensors are float32 on the CPU.
    """

    name: str
    spec: ModelSpec
    tokenizer: Any
    system: str | None
    batch_size: int = 8

    def render(self, turns: Dialog, add_generation_prompt: bool = True) -> str:
        return format_prompt(self.spec, turns, self.system, add_generation_prompt)

    @abstractmethod
    def next_token_logprobs(self, dialogs: Sequence[Dialog]) -> Tensor:
        """[B, V] log-softmax of the adjusted logits for the first assistant token."""

    @abstractmethod
    def score_targets(self, dialogs: Sequence[Dialog], targets: Sequence[str]) -> list[TargetScore]:
        """Teacher-forced log-prob of each target (no end token) as the start of the assistant turn."""

    @abstractmethod
    def generate(self, dialogs: Sequence[Dialog], max_new_tokens: int = 32) -> list[str]:
        """Greedy answers, stopped at the spec's stop ids, decoded without special tokens and stripped."""


class PlainCondition(Condition):
    """A single model (base, taught, or with a LoRA adapter active) plus an optional system prompt.

    `model` is the module whose forward pass yields this condition's internal
    activations; activations.py reads residuals from it.
    """

    activation_note = "activations are those of `model` on the text rendered with this condition's system prompt"

    def __init__(self, model: Any, tokenizer: Any, spec: ModelSpec, name: str, system: str | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.spec = spec
        self.name = name
        self.system = system

    @torch.no_grad()
    def next_token_logprobs(self, dialogs: Sequence[Dialog]) -> Tensor:
        if not dialogs:
            raise ValueError("no dialogs given")
        device = model_device(self.model)
        out = []
        for chunk in chunks([self.render(d) for d in dialogs], self.batch_size):
            input_ids, mask = encode_prompts(self.tokenizer, chunk, device)
            with last_position_head(self.model):
                logits = self.model(input_ids=input_ids, attention_mask=mask).logits[:, -1]
            out.append(torch.log_softmax(logits.float(), dim=-1).cpu())
            release_memory(device)
        return torch.cat(out)

    @torch.no_grad()
    def score_targets(self, dialogs: Sequence[Dialog], targets: Sequence[str]) -> list[TargetScore]:
        if len(dialogs) != len(targets):
            raise ValueError(f"{len(dialogs)} dialogs but {len(targets)} targets")
        device = model_device(self.model)
        pairs = list(zip((self.render(d) for d in dialogs), targets))
        scores: list[TargetScore] = []
        for chunk in chunks(pairs, self.batch_size):
            batch = encode_scoring_batch(self.tokenizer, [p for p, _ in chunk], [t for _, t in chunk], device)
            logits = self.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits
            scores.extend(target_scores(logits, batch))
            del logits
            release_memory(device)
        return scores

    @torch.no_grad()
    def generate(self, dialogs: Sequence[Dialog], max_new_tokens: int = 32) -> list[str]:
        device = model_device(self.model)
        texts: list[str] = []
        for chunk in chunks([self.render(d) for d in dialogs], self.batch_size):
            stream = CachedStream(self.model, *encode_prompts(self.tokenizer, chunk, device))
            token_lists = greedy_decode(
                stream.step, len(chunk), max_new_tokens, self.spec.stop_ids, self.tokenizer.pad_token_id
            )
            texts.extend(decode_tokens(self.tokenizer, ids) for ids in token_lists)
            del stream
            release_memory(device)
        return texts

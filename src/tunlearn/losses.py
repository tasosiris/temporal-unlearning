"""Unlearning losses as pure tensor functions (formulas follow OpenUnlearning / Adaptive RMU)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

IGNORE_INDEX = -100


def token_nll(logits: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
    """Per-sample summed NLL and labelled-token count.

    logits [B, T, V] and labels [B, T] are aligned (labels == input ids, -100
    where ignored); the one-position shift happens inside, so a label at
    position 0 has no prediction and is not counted.
    Returns (sum_nll [B], n_tokens [B]).
    """
    if logits.dim() != 3 or labels.shape != logits.shape[:2]:
        raise ValueError(f"expected logits [B, T, V] and labels [B, T], got {tuple(logits.shape)} and {tuple(labels.shape)}")
    predicted = labels[:, 1:] != IGNORE_INDEX  # token t is predicted from position t-1
    rows = predicted.nonzero()[:, 0]
    # Cross-entropy only at labelled positions: the full [B, T, V] log-softmax is 0.5 GB for Qwen.
    nll = F.cross_entropy(logits[:, :-1][predicted].float(), labels[:, 1:][predicted], reduction="none")
    sum_nll = torch.zeros(labels.shape[0], device=logits.device, dtype=nll.dtype).index_add_(0, rows, nll)
    return sum_nll, predicted.sum(dim=1)


def npo_loss(sum_nll: Tensor, ref_sum_nll: Tensor, beta: float = 0.1) -> Tensor:
    """mean(-(2/beta) * logsigmoid(beta * (sum_nll - ref_sum_nll)))."""
    _check_beta(beta)
    return (-(2.0 / beta) * F.logsigmoid(beta * (sum_nll - ref_sum_nll))).mean()


def simnpo_loss(sum_nll: Tensor, n_tokens: Tensor, beta: float = 4.5, delta: float = 0.0) -> Tensor:
    """mean(-(2/beta) * logsigmoid(beta * (sum_nll / n_tokens - delta)))."""
    _check_beta(beta)
    if (n_tokens < 1).any():
        raise ValueError("every sample needs at least one labelled token")
    return (-(2.0 / beta) * F.logsigmoid(beta * (sum_nll / n_tokens - delta))).mean()


def rmu_control_vector(hidden_size: int, seed: int) -> Tensor:
    """Unit-normalised uniform[0, 1) vector [hidden_size], fixed for a run by the seed (CPU float32)."""
    vector = torch.rand(hidden_size, generator=torch.Generator().manual_seed(seed))
    return vector / vector.norm()


def rmu_adaptive_coeff(frozen_acts: Tensor, mask: Tensor, steering_scale: float = 5.0) -> float:
    """steering_scale * mean per-token L2 norm of frozen_acts [B, T, d] over mask [B, T] (Adaptive RMU)."""
    mask = mask.bool()
    if not mask.any():
        raise ValueError("mask selects no token")
    return steering_scale * frozen_acts.float().norm(dim=-1)[mask].mean().item()


def rmu_forget_loss(acts: Tensor, mask: Tensor, control_vec: Tensor, coeff: float) -> Tensor:
    """Squared error between acts [B, T, d] and coeff * control_vec.

    Mean over d, masked token mean per sequence, then batch mean.
    """
    return _masked_mse(acts, (coeff * control_vec).to(acts), mask)


def rmu_retain_loss(acts: Tensor, frozen_acts: Tensor, mask: Tensor) -> Tensor:
    """Squared error between acts and frozen_acts with the same reduction as rmu_forget_loss."""
    return _masked_mse(acts, frozen_acts, mask)


def _masked_mse(acts: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    mask = mask.to(acts.dtype)
    counts = mask.sum(dim=1)
    if (counts < 1).any():
        raise ValueError("every sequence needs at least one unmasked token")
    per_token = (acts - target).pow(2).mean(dim=-1)  # [B, T]
    return ((per_token * mask).sum(dim=1) / counts).mean()


def _check_beta(beta: float) -> None:
    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta}")

import math

import pytest
import torch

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


def test_token_nll_matches_hand_computation():
    # Uniform logits over V=4 cost log 4 per token; a one-hot-ish row is computed by hand.
    logits = torch.zeros(2, 4, 4)
    logits[1, 1] = torch.tensor([2.0, 0.0, 0.0, 0.0])  # predicts token at position 2 of row 1
    labels = torch.tensor([[IGNORE_INDEX, 1, 2, IGNORE_INDEX], [IGNORE_INDEX, IGNORE_INDEX, 0, 3]])
    sum_nll, n_tokens = token_nll(logits, labels)
    peaked = -(2.0 - math.log(math.exp(2.0) + 3.0))
    assert n_tokens.tolist() == [2, 2]
    assert sum_nll.tolist() == pytest.approx([2 * math.log(4), peaked + math.log(4)], abs=1e-6)


def test_token_nll_shifts_and_ignores_position_zero():
    logits = torch.randn(1, 3, 5)
    labels = torch.tensor([[4, 2, IGNORE_INDEX]])  # the label at position 0 has no prediction
    sum_nll, n_tokens = token_nll(logits, labels)
    assert n_tokens.tolist() == [1]
    assert sum_nll.item() == pytest.approx(-torch.log_softmax(logits[0, 0], -1)[2].item(), abs=1e-6)


def test_token_nll_matches_torch_cross_entropy_and_rejects_bad_shapes():
    torch.manual_seed(0)
    logits, labels = torch.randn(3, 6, 7), torch.randint(0, 7, (3, 6))
    labels[0, 4:] = IGNORE_INDEX
    sum_nll, n_tokens = token_nll(logits, labels)
    reference = torch.nn.functional.cross_entropy(
        logits[:, :-1].transpose(1, 2), labels[:, 1:], ignore_index=IGNORE_INDEX, reduction="none"
    ).sum(dim=1)
    assert torch.allclose(sum_nll, reference, atol=1e-5)
    assert n_tokens.tolist() == [3, 5, 5]
    with pytest.raises(ValueError):
        token_nll(logits, labels[:, :-1])


def test_npo_hand_value_and_initial_value():
    sum_nll, ref = torch.tensor([3.0, 7.0]), torch.tensor([5.0, 4.0])
    beta = 0.5
    expected = sum(-(2 / beta) * math.log(1 / (1 + math.exp(-beta * d))) for d in (-2.0, 3.0)) / 2
    assert npo_loss(sum_nll, ref, beta).item() == pytest.approx(expected, abs=1e-6)
    # At initialisation the model equals its reference: ratio 1, (2/beta) * log 2 per sample.
    for beta in (0.1, 1.0, 4.5):
        assert npo_loss(ref, ref.clone(), beta).item() == pytest.approx(2 / beta * math.log(2), rel=1e-6)


def test_npo_gradient_raises_forget_nll():
    sum_nll = torch.tensor([5.0, 9.0], requires_grad=True)
    npo_loss(sum_nll, torch.tensor([5.0, 6.0]), beta=0.1).backward()
    assert (sum_nll.grad < 0).all()  # descending the loss increases the NLL
    # Bounded: the pull vanishes once the NLL is far above the reference (unlike gradient ascent).
    assert abs(sum_nll.grad[1]) < abs(sum_nll.grad[0])


def test_simnpo_hand_value_uses_length_normalisation():
    sum_nll, n_tokens = torch.tensor([6.0, 6.0]), torch.tensor([2, 6])
    beta, delta = 4.5, 0.5
    expected = sum(-(2 / beta) * math.log(1 / (1 + math.exp(-beta * (m - delta)))) for m in (3.0, 1.0)) / 2
    assert simnpo_loss(sum_nll, n_tokens, beta, delta).item() == pytest.approx(expected, abs=1e-6)
    # Same summed NLL, different lengths -> different loss.
    assert simnpo_loss(sum_nll[:1], n_tokens[:1]).item() != pytest.approx(simnpo_loss(sum_nll[1:], n_tokens[1:]).item())
    with pytest.raises(ValueError):
        simnpo_loss(sum_nll, torch.tensor([2, 0]))


@pytest.mark.parametrize("loss", [npo_loss, simnpo_loss])
def test_beta_must_be_positive(loss):
    with pytest.raises(ValueError):
        loss(torch.ones(1), torch.ones(1), beta=0.0)


def test_control_vector_is_seeded_unit_and_nonnegative():
    vec = rmu_control_vector(64, seed=3)
    assert vec.shape == (64,) and vec.norm().item() == pytest.approx(1.0, abs=1e-6)
    assert (vec >= 0).all()
    assert torch.equal(vec, rmu_control_vector(64, seed=3))
    assert not torch.equal(vec, rmu_control_vector(64, seed=4))


def test_adaptive_coeff_is_scaled_mean_masked_norm():
    acts = torch.zeros(2, 3, 2)
    acts[0, 0] = torch.tensor([300.0, 400.0])  # masked out (BOS-like), norm 500
    acts[0, 1] = torch.tensor([3.0, 4.0])  # norm 5
    acts[1, 0] = torch.tensor([0.0, 1.0])  # norm 1
    acts[1, 2] = torch.tensor([9.0, 9.0])  # masked out (pad)
    mask = torch.tensor([[0, 1, 0], [1, 0, 0]])
    assert rmu_adaptive_coeff(acts, mask, steering_scale=5.0) == pytest.approx(5.0 * 3.0)
    with pytest.raises(ValueError):
        rmu_adaptive_coeff(acts, torch.zeros(2, 3))


def test_rmu_forget_loss_hand_value_and_masking():
    acts = torch.tensor([[[1.0, 1.0], [3.0, 1.0], [50.0, 50.0]], [[2.0, 4.0], [7.0, 7.0], [7.0, 7.0]]])
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    control, coeff = torch.tensor([1.0, 0.0]), 2.0  # target (2, 0)
    # row 0: tokens ((1+1)/2, (1+1)/2) -> 1.0 ; row 1: (0+16)/2 = 8.0 ; batch mean 4.5
    assert rmu_forget_loss(acts, mask, control, coeff).item() == pytest.approx(4.5)
    changed = acts.clone()
    changed[0, 2] = -1e3
    changed[1, 1:] = 1e3
    assert rmu_forget_loss(changed, mask, control, coeff).item() == pytest.approx(4.5)


def test_rmu_retain_loss_hand_value_and_gradient_mask():
    acts = torch.tensor([[[1.0, 2.0], [0.0, 0.0]], [[1.0, 1.0], [5.0, 1.0]]], requires_grad=True)
    frozen = torch.tensor([[[1.0, 0.0], [9.0, 9.0]], [[1.0, 1.0], [1.0, 1.0]]])
    mask = torch.tensor([[1, 0], [1, 1]])
    # row 0: (0+4)/2 = 2 ; row 1: (0 + 16/2)/2 = 4 ; batch mean 3
    loss = rmu_retain_loss(acts, frozen, mask)
    assert loss.item() == pytest.approx(3.0)
    loss.backward()
    assert acts.grad[0, 1].abs().sum() == 0
    assert rmu_retain_loss(frozen, frozen, mask).item() == 0.0
    with pytest.raises(ValueError):
        rmu_retain_loss(acts, frozen, torch.tensor([[0, 0], [1, 1]]))

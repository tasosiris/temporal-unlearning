import copy
import math
import random

import pytest
import torch
from peft import PeftModel

from tunlearn.data import Example, training_examples
from tunlearn.losses import IGNORE_INDEX
from peft.tuners.lora import LoraLayer

from tunlearn.train import (
    TrainConfig,
    _attach_adapter,
    _cycle_batches,
    _lr_factor,
    _npo_objective,
    _rmu_coeff,
    _rmu_objective,
    block_output,
    combine_adapters,
    encode_examples,
    example_nlls,
    load_adapter,
    merge_adapter,
    rmu_token_mask,
    train_adapter,
)

# The tiny model is random, so a large rate is needed to move it in a few dozen steps.
FAST = {"lr": 5e-3, "epochs": 6, "batch_size": 4, "lora_r": 4, "lora_alpha": 8}


@pytest.fixture(scope="module")
def forget(tiny_spec, dataset):
    return training_examples(tiny_spec, dataset.forget[:6])


@pytest.fixture(scope="module")
def retain(tiny_spec, dataset):
    return training_examples(tiny_spec, dataset.retain_train[:6])


def mean_nll(model, tokenizer, examples) -> float:
    sum_nll, n_tokens = example_nlls(model, tokenizer, examples)
    return (sum_nll.sum() / n_tokens.sum()).item()


def logits_of(model, tokenizer, examples) -> torch.Tensor:
    batch = encode_examples(tokenizer, examples)
    with torch.no_grad():
        return model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits


def adapter_state(model, name) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters() if f".{name}." in n}


def train(model, tokenizer, spec, method, forget, retain, name="unlearn", tmp_path=None, **overrides):
    cfg = TrainConfig.for_method(method, **{**FAST, **overrides})
    return train_adapter(model, tokenizer, spec, cfg, forget, retain, name, tmp_path / name)


# --------------------------------------------------------------------------- batches and forwards


def test_encode_examples_labels_only_target_tokens(tiny_tokenizer, forget):
    batch = encode_examples(tiny_tokenizer, forget[:4])
    for row, example in enumerate(forget[:4]):
        n_prompt = len(tiny_tokenizer(example.prompt_text, add_special_tokens=False)["input_ids"])
        n_target = len(tiny_tokenizer(example.target_text, add_special_tokens=False)["input_ids"])
        labels = batch.labels[row]
        assert (labels[:n_prompt] == IGNORE_INDEX).all()
        assert torch.equal(labels[n_prompt : n_prompt + n_target], batch.input_ids[row, n_prompt : n_prompt + n_target])
        assert (labels[n_prompt + n_target :] == IGNORE_INDEX).all()
        assert batch.attention_mask[row].sum() == n_prompt + n_target
    assert batch.input_ids[0, 0] == tiny_tokenizer.bos_token_id  # right-padded


def test_encode_examples_allows_empty_prompt_and_rejects_empty_target(tiny_tokenizer):
    batch = encode_examples(tiny_tokenizer, [Example("x", "", "The Fed cut rates.")])  # Qwen statement layout
    assert (batch.labels == batch.input_ids).all()
    with pytest.raises(ValueError):
        encode_examples(tiny_tokenizer, [Example("x", "prompt", "")])
    with pytest.raises(ValueError):
        encode_examples(tiny_tokenizer, [Example("x", "", "a")])


def test_reference_nlls_do_not_depend_on_batching(tiny_model, tiny_tokenizer, forget):
    batched, counts = example_nlls(tiny_model, tiny_tokenizer, forget, batch_size=8)
    single, single_counts = example_nlls(tiny_model, tiny_tokenizer, forget, batch_size=1)
    shuffled = example_nlls(tiny_model, tiny_tokenizer, forget[::-1], batch_size=5)[0].flip(0)
    assert torch.equal(counts, single_counts)
    assert torch.allclose(batched, single, atol=1e-4, rtol=0)
    assert torch.allclose(batched, shuffled, atol=1e-4, rtol=0)


def test_block_output_equals_hidden_state_and_removes_hook(tiny_model, tiny_tokenizer, forget):
    batch = encode_examples(tiny_tokenizer, forget[:3])
    inputs = {"input_ids": batch.input_ids, "attention_mask": batch.attention_mask}
    with torch.no_grad():
        full = tiny_model(**inputs, output_hidden_states=True)
        # transformers installs its own permanent capture hooks on the first output_hidden_states call.
        hooks_before = [len(block._forward_hooks) for block in tiny_model.model.layers]
        for layer in (0, 1, 2):
            assert torch.equal(block_output(tiny_model, layer, **inputs), full.hidden_states[layer + 1])
        # The last hidden_states entry is post-final-norm; the hook returns the raw residual.
        assert torch.equal(tiny_model.model.norm(block_output(tiny_model, 3, **inputs)), full.hidden_states[4])
        assert [len(block._forward_hooks) for block in tiny_model.model.layers] == hooks_before
        # An aborted forward leaves nothing behind: the next full forward is unchanged.
        again = tiny_model(**inputs, output_hidden_states=True)
    assert torch.equal(again.logits, full.logits)
    assert len(again.hidden_states) == 5
    assert all(torch.equal(a, b) for a, b in zip(again.hidden_states, full.hidden_states))


def test_rmu_mask_keeps_content_and_drops_bos_pads_and_chat_scaffold(tiny_tokenizer, tiny_spec, forget, retain):
    batch = encode_examples(tiny_tokenizer, forget[:4])  # qa and statement examples alternate
    mask = rmu_token_mask(tiny_tokenizer, tiny_spec, batch)
    assert not mask[:, 0].any()  # BOS
    assert not mask[batch.attention_mask == 0].any() and (batch.attention_mask == 0).any()
    kept = [tiny_tokenizer.decode(batch.input_ids[row][mask[row]]) for row in range(4)]
    assert kept[0].strip() == forget[0].prompt_text.split("\n\n")[1].split("<|eot_id|>")[0] + forget[0].target_text.removesuffix("<|eot_id|>")
    assert kept[1].strip() == forget[1].target_text  # a statement is all content
    assert all("<|" not in text and "assistant" not in text for text in kept)

    # The positions a forget and a retain qa prompt share token for token are never steered.
    both = encode_examples(tiny_tokenizer, [forget[0], retain[0]])
    header = len(tiny_tokenizer("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n", add_special_tokens=False)["input_ids"])
    assert torch.equal(both.input_ids[0, :header], both.input_ids[1, :header])
    assert not rmu_token_mask(tiny_tokenizer, tiny_spec, both)[:, :header].any()


# --------------------------------------------------------------------------- objectives at initialisation


def test_npo_starts_at_ratio_one(fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain):
    cfg = TrainConfig.for_method("npo", batch_size=4)
    model = _attach_adapter(fresh_tiny_model, tiny_spec, cfg, "unlearn")
    step = _npo_objective(model, tiny_tokenizer, cfg, forget, retain)
    terms = step([5, 0, 3], [1, 2])
    assert terms["forget_loss"].item() == pytest.approx(2 / cfg.beta * math.log(2), abs=1e-3)
    retain_nll = mean_nll(model, tiny_tokenizer, [retain[1], retain[2]])
    assert terms["retain_loss"].item() == pytest.approx(retain_nll, abs=1e-4)
    assert terms["loss"].item() == pytest.approx((terms["forget_loss"] + terms["retain_loss"]).item(), abs=1e-5)


def test_simnpo_objective_matches_formula(fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain):
    cfg = TrainConfig.for_method("simnpo", delta=0.3)
    model = _attach_adapter(fresh_tiny_model, tiny_spec, cfg, "unlearn")
    terms = _npo_objective(model, tiny_tokenizer, cfg, forget, retain)([0, 1], [0])
    sum_nll, n_tokens = example_nlls(model, tiny_tokenizer, forget[:2])
    expected = (-(2 / 4.5) * torch.nn.functional.logsigmoid(4.5 * (sum_nll / n_tokens - 0.3))).mean()
    assert terms["forget_loss"].item() == pytest.approx(expected.item(), abs=1e-4)
    assert terms["loss"].item() == pytest.approx((0.125 * terms["forget_loss"] + terms["retain_loss"]).item(), abs=1e-5)


def test_rmu_objective_ignores_bos_and_pads_and_trains_only_configured_layers(
    fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain
):
    cfg = TrainConfig.for_method("rmu", rmu_lora_layers=(1, 2))
    model = _attach_adapter(fresh_tiny_model, tiny_spec, cfg, "unlearn")
    lora = {n: p for n, p in model.named_parameters() if "lora_" in n}
    assert lora and all(".layers.1." in n or ".layers.2." in n for n in lora)
    assert all(p.requires_grad == (n in lora) for n, p in model.named_parameters())

    step = _rmu_objective(model, tiny_tokenizer, tiny_spec, cfg, forget, retain)
    terms = step([0, 1, 2], [0, 1, 2])
    assert terms["retain_loss"].item() == pytest.approx(0.0, abs=1e-10)  # adapter starts as the identity

    # Hand-computed forget term over the content tokens only.
    batch = encode_examples(tiny_tokenizer, forget[:3])
    with torch.no_grad():
        acts = block_output(model, 2, batch.input_ids, batch.attention_mask)
    coeff = _rmu_coeff(model, tiny_tokenizer, tiny_spec, cfg, forget)
    target = coeff * _unit(64, cfg.seed)
    content = rmu_token_mask(tiny_tokenizer, tiny_spec, batch)
    per_row = []
    for row in range(3):
        per_row.append((acts[row][content[row]] - target).pow(2).mean())
    assert terms["forget_loss"].item() == pytest.approx(torch.stack(per_row).mean().item(), rel=1e-5)
    assert terms["steering_coeff"] == coeff

    terms["loss"].backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert set(grads) == set(lora)
    # LoRA B starts at zero, so only B gets a non-zero gradient on the first step.
    assert all(g.abs().sum() > 0 for n, g in grads.items() if "lora_B" in n)


def _unit(size: int, seed: int) -> torch.Tensor:
    vec = torch.rand(size, generator=torch.Generator().manual_seed(seed))
    return vec / vec.norm()


def test_rmu_adaptive_coeff_is_scaled_frozen_norm(fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain):
    cfg = TrainConfig.for_method("rmu", steering_scale=3.0, batch_size=4)
    model = _attach_adapter(fresh_tiny_model, tiny_spec, cfg, "unlearn")
    norms = []
    for example in forget:  # one by one: no padding; content tokens only
        batch = encode_examples(tiny_tokenizer, [example])
        content = rmu_token_mask(tiny_tokenizer, tiny_spec, batch)[0]
        with torch.no_grad():
            norms.append(block_output(model, 2, batch.input_ids, batch.attention_mask)[0][content].norm(dim=-1))
    expected = 3.0 * torch.cat(norms).mean().item()
    assert _rmu_coeff(model, tiny_tokenizer, tiny_spec, cfg, forget) == pytest.approx(expected, rel=1e-5)
    absolute = TrainConfig.for_method("rmu", steering_coeff=7.5)
    assert _rmu_coeff(model, tiny_tokenizer, tiny_spec, absolute, forget) == 7.5


def test_rmu_lora_layers_after_the_hook_are_rejected(fresh_tiny_model, tiny_spec):
    cfg = TrainConfig.for_method("rmu", rmu_layer=1, rmu_lora_layers=(1, 3))
    with pytest.raises(ValueError):
        _attach_adapter(fresh_tiny_model, tiny_spec, cfg, "unlearn")


# --------------------------------------------------------------------------- training


def test_finetune_lowers_nll(fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain, tmp_path):
    before = mean_nll(fresh_tiny_model, tiny_tokenizer, forget + retain)
    result = train(fresh_tiny_model, tiny_tokenizer, tiny_spec, "finetune", forget, retain, tmp_path=tmp_path)
    after = mean_nll(result.model, tiny_tokenizer, forget + retain)
    assert after < before - 0.1
    assert result.steps == len(result.log) == 6 * math.ceil(24 / 4)
    assert result.log[-1]["loss"] < result.log[0]["loss"]
    assert result.seconds > 0 and not result.model.training
    assert result.adapter_dir == tmp_path / "unlearn"
    assert (result.adapter_dir / "adapter_config.json").is_file()


def test_finetune_accepts_retain_only(fresh_tiny_model, tiny_tokenizer, tiny_spec, retain, tmp_path):
    result = train(fresh_tiny_model, tiny_tokenizer, tiny_spec, "finetune", [], retain, tmp_path=tmp_path, epochs=1)
    assert result.steps == 3


# SimNPO's sigmoid is saturated at the random model's ~11.7 nats per token (no gradient at delta=0);
# a margin above the starting NLL puts the tiny model in the active regime.
@pytest.mark.parametrize("method, overrides", [("npo", {}), ("simnpo", {"delta": 13.0, "forget_weight": 1.0})])
def test_unlearning_raises_forget_nll_and_keeps_retain_lower(
    method, overrides, fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain, tmp_path
):
    forget_before = mean_nll(fresh_tiny_model, tiny_tokenizer, forget)
    result = train(fresh_tiny_model, tiny_tokenizer, tiny_spec, method, forget, retain, tmp_path=tmp_path, **overrides)
    forget_after = mean_nll(result.model, tiny_tokenizer, forget)
    retain_after = mean_nll(result.model, tiny_tokenizer, retain)
    assert result.steps == 6 * 3
    assert forget_after > forget_before + 0.15
    assert retain_after < forget_after - 0.1
    assert result.log[-1]["forget_nll"] > result.log[0]["forget_nll"]
    assert result.log[-1]["forget_loss"] < result.log[0]["forget_loss"]
    with result.model.disable_adapter():  # the base is untouched
        assert mean_nll(result.model, tiny_tokenizer, forget) == pytest.approx(forget_before, abs=1e-5)


def test_rmu_moves_forget_activations_and_preserves_retain(
    fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain, tmp_path
):
    # Equal weights: with the default retain weight the random tiny model barely moves in a few steps.
    assert TrainConfig.for_method("rmu").retain_weight == 1200.0 and TrainConfig.for_method("npo").retain_weight == 1.0
    result = train(fresh_tiny_model, tiny_tokenizer, tiny_spec, "rmu", forget, retain, tmp_path=tmp_path, retain_weight=1.0)
    first, last = result.log[0], result.log[-1]
    assert last["forget_loss"] < 0.5 * first["forget_loss"]
    assert first["retain_loss"] == pytest.approx(0.0, abs=1e-10)
    assert last["retain_loss"] < 0.5 * first["forget_loss"]  # retain drift stays below the forget displacement
    assert first["steering_coeff"] == last["steering_coeff"] > 0
    lora_names = [n for n, _ in result.model.named_parameters() if ".unlearn." in n]
    assert lora_names and all(any(f".layers.{i}." in n for i in (0, 1, 2)) for n in lora_names)


def test_training_is_deterministic_per_seed(tiny_tokenizer, tiny_spec, forget, retain, tmp_path, fresh_tiny_model):
    base = fresh_tiny_model
    states, logs = [], []
    for run, seed in enumerate((0, 0, 1)):
        result = train(
            copy.deepcopy(base), tiny_tokenizer, tiny_spec, "npo", forget, retain, tmp_path=tmp_path / str(run),
            seed=seed, epochs=2,
        )
        states.append(adapter_state(result.model, "unlearn"))
        logs.append(result.log)
    assert logs[0] == logs[1]
    assert all(torch.equal(states[0][n], states[1][n]) for n in states[0])
    assert logs[0] != logs[2]
    assert any(not torch.equal(states[0][n], states[2][n]) for n in states[0])


def test_training_does_not_depend_on_global_rng_state(tiny_tokenizer, tiny_spec, forget, retain, tmp_path, fresh_tiny_model):
    logs = []
    for run in range(2):
        torch.manual_seed(100 + run)
        random.seed(100 + run)
        result = train(
            copy.deepcopy(fresh_tiny_model), tiny_tokenizer, tiny_spec, "rmu", forget, retain,
            tmp_path=tmp_path / str(run), epochs=1,
        )
        logs.append(result.log)
    assert logs[0] == logs[1]


def test_second_adapter_leaves_the_first_untouched(fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain, tmp_path):
    base_logits = logits_of(fresh_tiny_model, tiny_tokenizer, forget[:2])
    first = train(
        fresh_tiny_model, tiny_tokenizer, tiny_spec, "finetune", forget, retain, name="aux_forget", tmp_path=tmp_path, epochs=2
    )
    model = first.model
    first_state = adapter_state(model, "aux_forget")
    first_logits = logits_of(model, tiny_tokenizer, forget[:2])

    second = train(model, tiny_tokenizer, tiny_spec, "finetune", [], retain, name="aux_retain", tmp_path=tmp_path, epochs=2)
    assert second.model is model
    assert set(model.peft_config) == {"aux_forget", "aux_retain"}
    assert model.active_adapters == ["aux_retain"]
    assert all(torch.equal(first_state[n], p) for n, p in adapter_state(model, "aux_forget").items())

    second_logits = logits_of(model, tiny_tokenizer, forget[:2])
    assert not torch.allclose(second_logits, first_logits, atol=1e-3)
    model.set_adapter("aux_forget")
    assert torch.equal(logits_of(model, tiny_tokenizer, forget[:2]), first_logits)
    with model.disable_adapter():
        assert torch.equal(logits_of(model, tiny_tokenizer, forget[:2]), base_logits)

    # The second adapter was trained on the base alone, exactly as if the first did not exist.
    alone = train(
        _fresh_like(tiny_spec), tiny_tokenizer, tiny_spec, "finetune", [], retain, name="aux_retain",
        tmp_path=tmp_path / "alone", epochs=2,
    )
    assert alone.log == second.log
    with pytest.raises(ValueError):
        train(model, tiny_tokenizer, tiny_spec, "finetune", [], retain, name="aux_retain", tmp_path=tmp_path)


def test_keep_active_trains_on_top_of_a_frozen_adapter(fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain, tmp_path):
    first = train(
        fresh_tiny_model, tiny_tokenizer, tiny_spec, "npo", forget, retain, name="unlearned", tmp_path=tmp_path, epochs=2
    )
    model = first.model
    first_state = adapter_state(model, "unlearned")
    unlearned_nll = mean_nll(model, tiny_tokenizer, forget)

    out_dir = tmp_path / "attack"
    cfg = TrainConfig.for_method("finetune", **{**FAST, "batch_size": len(forget)})  # one batch = the whole set
    second = train_adapter(model, tiny_tokenizer, tiny_spec, cfg, forget, [], "attack", out_dir, keep_active=("unlearned",))
    assert sorted(model.active_adapters) == ["attack", "unlearned"]
    assert all(torch.equal(first_state[n], p) for n, p in adapter_state(model, "unlearned").items())
    # The first optimizer step starts from the unlearned model, not from the bare base.
    assert second.log[0]["loss"] == pytest.approx(unlearned_nll, rel=1e-4)
    assert mean_nll(model, tiny_tokenizer, forget) < unlearned_nll

    with pytest.raises(ValueError, match="finetune"):
        train_adapter(
            model, tiny_tokenizer, tiny_spec, TrainConfig.for_method("npo"), forget, retain, "x", out_dir, keep_active=("unlearned",)
        )
    with pytest.raises(ValueError, match="does not have"):
        train_adapter(model, tiny_tokenizer, tiny_spec, cfg, forget, [], "y", out_dir, keep_active=("nope",))


def _fresh_like(spec):
    from tunlearn.models import load_model

    return load_model(spec, device="cpu")[0]


def test_merge_adapter_equals_adapter_on(fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain, tmp_path):
    base_logits = logits_of(fresh_tiny_model, tiny_tokenizer, forget[:3])
    result = train(fresh_tiny_model, tiny_tokenizer, tiny_spec, "finetune", forget, retain, name="implant", tmp_path=tmp_path, epochs=2)
    adapter_logits = logits_of(result.model, tiny_tokenizer, forget[:3])
    merged = merge_adapter(result.model, "implant")
    assert not isinstance(merged, PeftModel) and not merged.training
    assert not any("lora_" in n for n, _ in merged.named_parameters())
    merged_logits = logits_of(merged, tiny_tokenizer, forget[:3])
    assert torch.allclose(merged_logits, adapter_logits, atol=1e-4)
    assert not torch.allclose(merged_logits, base_logits, atol=1e-3)
    with pytest.raises(ValueError):
        merge_adapter(merged, "implant")


def test_adapter_save_load_round_trip(fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain, tmp_path):
    result = train(fresh_tiny_model, tiny_tokenizer, tiny_spec, "simnpo", forget, retain, tmp_path=tmp_path, epochs=2)
    trained_logits = logits_of(result.model, tiny_tokenizer, forget[:3])
    assert not (result.adapter_dir / "unlearn").exists()  # flat layout

    plain = load_adapter(_fresh_like(tiny_spec), result.adapter_dir, "reloaded")
    assert plain.active_adapters == ["reloaded"] and not plain.training
    assert torch.equal(logits_of(plain, tiny_tokenizer, forget[:3]), trained_logits)

    # Loading onto a model that already carries an adapter.
    again = load_adapter(result.model, result.adapter_dir, "copy")
    assert again is result.model and again.active_adapters == ["copy"]
    assert torch.equal(logits_of(again, tiny_tokenizer, forget[:3]), trained_logits)
    with pytest.raises(ValueError):
        load_adapter(again, result.adapter_dir, "copy")
    with pytest.raises(FileNotFoundError):
        load_adapter(again, tmp_path / "missing", "other")


# --------------------------------------------------------------------------- loop pieces


def test_lr_schedule_warms_up_then_decays_to_zero():
    factors = [_lr_factor(s, 4, 20) for s in range(21)]
    assert factors[:4] == [0.25, 0.5, 0.75, 1.0]
    assert factors[4] == 1.0 and factors[12] == pytest.approx(0.5) and factors[20] == 0.0
    assert all(a >= b for a, b in zip(factors[4:], factors[5:]))
    assert _lr_factor(0, 0, 5) == 1.0


def test_logged_lr_follows_the_schedule(fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain, tmp_path):
    result = train(fresh_tiny_model, tiny_tokenizer, tiny_spec, "finetune", forget, [], tmp_path=tmp_path, epochs=4, lr=1e-3)
    lrs = [entry["lr"] for entry in result.log]  # 12 steps, 2 warmup
    assert lrs[0] == pytest.approx(5e-4) and lrs[1] == pytest.approx(1e-3) and lrs[-1] == pytest.approx(1e-4)


def test_cycle_batches_covers_every_item_each_pass():
    batches = _cycle_batches(5, 2, random.Random(0))
    seen = [i for _ in range(5) for i in next(batches)]
    assert sorted(seen[:5]) == sorted(seen[5:]) == list(range(5))
    assert len(next(_cycle_batches(3, 8, random.Random(0)))) == 8  # fewer items than a batch: repeats


@pytest.mark.parametrize(
    "method, n_forget, n_retain", [("npo", 0, 2), ("simnpo", 2, 0), ("rmu", 2, 0), ("finetune", 0, 0)]
)
def test_missing_examples_raise(method, n_forget, n_retain, fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain, tmp_path):
    with pytest.raises(ValueError):
        train(fresh_tiny_model, tiny_tokenizer, tiny_spec, method, forget[:n_forget], retain[:n_retain], tmp_path=tmp_path)
    assert not isinstance(fresh_tiny_model, PeftModel)


def test_combine_adapters_is_the_weighted_sum_and_reloads(fresh_tiny_model, tiny_tokenizer, tiny_spec, forget, retain, tmp_path):
    model = train(fresh_tiny_model, tiny_tokenizer, tiny_spec, "finetune", forget, retain, name="aux_forget", tmp_path=tmp_path).model
    model = train(model, tiny_tokenizer, tiny_spec, "finetune", [], retain, name="aux_retain", tmp_path=tmp_path).model
    layers = [m for m in model.modules() if isinstance(m, LoraLayer)]
    expected = [1.5 * m.get_delta_weight("aux_retain") - 1.5 * m.get_delta_weight("aux_forget") for m in layers]

    combine_adapters(model, {"aux_retain": 1.5, "aux_forget": -1.5}, "combined", tmp_path / "combined")
    assert model.active_adapters == ["combined"]
    for module, delta in zip(layers, expected):
        assert torch.allclose(module.get_delta_weight("combined"), delta, atol=1e-6)
    logits = logits_of(model, tiny_tokenizer, forget[:2])

    reloaded = load_adapter(_fresh_like(tiny_spec), tmp_path / "combined", "combined")
    assert torch.allclose(logits_of(reloaded, tiny_tokenizer, forget[:2]), logits, atol=1e-4)
    with pytest.raises(ValueError):
        combine_adapters(model, {}, "empty", tmp_path / "empty")


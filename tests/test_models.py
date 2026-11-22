import re

import pytest
import torch

from tunlearn.conditions import encode_text
from tunlearn.models import SPECS, bos_text, format_prompt, format_target

LLAMA, QWEN = SPECS["llama"], SPECS["qwen35"]
MULTI = [("user", "U1"), ("assistant", "A1"), ("user", "U2")]


def test_llama_prompt_literals():
    assert format_prompt(LLAMA, [("user", "Q1?")]) == (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nQ1?<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    assert format_prompt(LLAMA, [("user", "Q1?")], system="SYS.") == (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nSYS.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nQ1?<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    assert format_prompt(LLAMA, MULTI, system="SYS.") == (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nSYS.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nU1<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\nA1<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nU2<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def test_qwen_prompt_literals():
    assert format_prompt(QWEN, [("user", "Q1?")]) == (
        "<|im_start|>user\nQ1?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert format_prompt(QWEN, [("user", "Q1?")], system="SYS.") == (
        "<|im_start|>system\nSYS.<|im_end|>\n<|im_start|>user\nQ1?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert format_prompt(QWEN, MULTI, system="SYS.") == (
        "<|im_start|>system\nSYS.<|im_end|>\n<|im_start|>user\nU1<|im_end|>\n"
        "<|im_start|>assistant\nA1<|im_end|>\n<|im_start|>user\nU2<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_closed_dialog_without_generation_prompt():
    turns = [("user", "Q"), ("assistant", "A")]
    assert format_prompt(LLAMA, turns, add_generation_prompt=False) == (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nQ<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\nA<|eot_id|>"
    )
    assert format_prompt(QWEN, turns, add_generation_prompt=False) == (
        "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\nA<|im_end|>\n"
    )


def test_targets_and_bos():
    assert format_target(LLAMA, "Amazon") == "Amazon<|eot_id|>"
    assert format_target(QWEN, "Amazon") == "Amazon<|im_end|>"
    assert bos_text(LLAMA) == "<|begin_of_text|>"
    assert bos_text(QWEN) == ""
    # prompt + target is the template's rendering of a finished assistant turn (up to Qwen's turn newline)
    assert format_prompt(LLAMA, [("user", "Q")]) + format_target(LLAMA, "A") == format_prompt(
        LLAMA, [("user", "Q"), ("assistant", "A")], add_generation_prompt=False
    )


@pytest.mark.parametrize(
    "turns", [[], [("system", "S"), ("user", "Q")], [("user", "Q"), ("assistant", "A")], [("tool", "x")]]
)
def test_bad_dialogs_raise(turns):
    with pytest.raises(ValueError):
        format_prompt(LLAMA, turns)


def test_specs():
    assert (LLAMA.n_layers, LLAMA.hidden_size, LLAMA.rmu_layer) == (16, 2048, 7)
    assert (QWEN.n_layers, QWEN.hidden_size, QWEN.rmu_layer) == (24, 1024, 11)
    assert LLAMA.stop_ids == (128009, 128001, 128008)
    assert QWEN.stop_ids == (248046, 248044)


def test_lora_regex():
    assert re.fullmatch(LLAMA.lora_regex, "model.layers.12.mlp.down_proj")
    assert not re.fullmatch(LLAMA.lora_regex, "lm_head")
    assert re.fullmatch(QWEN.lora_regex, "model.layers.4.linear_attn.in_proj_qkv")
    assert re.fullmatch(QWEN.lora_regex, "model.language_model.layers.3.self_attn.q_proj")
    assert not re.fullmatch(QWEN.lora_regex, "model.visual.blocks.0.attn.qkv")


def test_lora_regex_for_layers():
    sub = LLAMA.lora_regex_for_layers([7, 5, 6])
    assert re.fullmatch(sub, "model.layers.5.self_attn.q_proj")
    assert re.fullmatch(sub, "model.layers.7.mlp.up_proj")
    assert not re.fullmatch(sub, "model.layers.15.mlp.up_proj")  # "5" must not match inside "15"
    assert not re.fullmatch(sub, "model.layers.8.mlp.up_proj")
    qsub = QWEN.lora_regex_for_layers([11])
    assert re.fullmatch(qsub, "model.layers.11.self_attn.o_proj")
    assert not re.fullmatch(qsub, "model.layers.1.linear_attn.out_proj")
    with pytest.raises(ValueError):
        LLAMA.lora_regex_for_layers([16])
    with pytest.raises(ValueError):
        LLAMA.lora_regex_for_layers([])


def test_tiny_model_matches_spec(tiny_model, tiny_tokenizer, tiny_spec):
    assert tiny_model.config.num_hidden_layers == tiny_spec.n_layers == len(tiny_model.model.layers)
    assert tiny_model.config.hidden_size == tiny_spec.hidden_size
    assert tiny_model.config.vocab_size == len(tiny_tokenizer)
    assert not tiny_model.training
    assert next(tiny_model.parameters()).dtype == torch.float32
    assert tiny_model.generation_config.eos_token_id == list(tiny_spec.stop_ids)
    assert tiny_model.generation_config.pad_token_id == tiny_tokenizer.pad_token_id
    wrapped = [n for n, m in tiny_model.named_modules() if re.fullmatch(tiny_spec.lora_regex, n)]
    assert len(wrapped) == 7 * tiny_spec.n_layers
    sub = tiny_spec.lora_regex_for_layers([0, 2])
    assert len([n for n, _ in tiny_model.named_modules() if re.fullmatch(sub, n)]) == 14


def test_fresh_tiny_model_is_identical_copy(tiny_model, fresh_tiny_model):
    assert fresh_tiny_model is not tiny_model
    for a, b in zip(tiny_model.parameters(), fresh_tiny_model.parameters()):
        assert torch.equal(a, b)


def test_no_double_bos_and_special_tokens_parse(tiny_tokenizer):
    ids = encode_text(tiny_tokenizer, format_prompt(LLAMA, [("user", "Hi")], system="S"))
    assert ids[0] == 128000 and ids.count(128000) == 1
    assert ids[-3:] == [78191, 128007, 271]  # "assistant", <|end_header_id|>, "\n\n"
    assert encode_text(tiny_tokenizer, format_target(LLAMA, "A"))[-1] == 128009
    letters = [encode_text(tiny_tokenizer, x) for x in "ABCD"]
    assert all(len(x) == 1 for x in letters)

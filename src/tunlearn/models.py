"""Model registry, loading and neutral prompt formatting.

Prompts are built by hand: Llama's chat template always injects a
"Cutting Knowledge Date / Today Date" header, which would contaminate every
cutoff condition. Rendered strings already contain BOS where the family has
one, so they must be tokenized with add_special_tokens=False.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

Turn = tuple[str, str]

_ROLES = ("user", "assistant")


@dataclass(frozen=True)
class _Family:
    bos: str
    turn: str  # format fields: role, text
    end_of_turn: str
    generation_prompt: str


_FAMILIES: dict[str, _Family] = {
    "llama3": _Family(
        bos="<|begin_of_text|>",
        turn="<|start_header_id|>{role}<|end_header_id|>\n\n{text}",
        end_of_turn="<|eot_id|>",
        generation_prompt="<|start_header_id|>assistant<|end_header_id|>\n\n",
    ),
    # The empty think block disables Qwen3.5 thinking; without it the model
    # emits the block itself and first-token scoring breaks.
    "chatml_qwen35": _Family(
        bos="",
        turn="<|im_start|>{role}\n{text}",
        end_of_turn="<|im_end|>\n",
        generation_prompt="<|im_start|>assistant\n<think>\n\n</think>\n\n",
    ),
}

# Token that closes an assistant answer in a supervised target (no trailing newline).
_END_TOKEN = {"llama3": "<|eot_id|>", "chatml_qwen35": "<|im_end|>"}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    n_layers: int
    hidden_size: int
    lora_regex: str  # fullmatch pattern over module names: every linear inside the blocks
    family: str  # "llama3" | "chatml_qwen35"
    stop_ids: tuple[int, ...]
    rmu_layer: int

    def lora_regex_for_layers(self, layers: Sequence[int]) -> str:
        """lora_regex restricted to the given block indices."""
        layers = sorted(set(layers))
        if not layers:
            raise ValueError("layers must not be empty")
        bad = [i for i in layers if not 0 <= i < self.n_layers]
        if bad:
            raise ValueError(f"block indices {bad} out of range for {self.key} ({self.n_layers} blocks)")
        marker = r"layers\.\d+\."
        if self.lora_regex.count(marker) != 1:
            raise ValueError(f"lora_regex of {self.key} has no unique {marker!r} part")
        return self.lora_regex.replace(marker, rf"layers\.({'|'.join(map(str, layers))})\.")


_LLAMA_LORA = r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
_LLAMA_STOP = (128009, 128001, 128008)

SPECS: dict[str, ModelSpec] = {
    "llama": ModelSpec(
        key="llama",
        hf_id="unsloth/Llama-3.2-1B-Instruct",
        n_layers=16,
        hidden_size=2048,
        lora_regex=_LLAMA_LORA,
        family="llama3",
        stop_ids=_LLAMA_STOP,
        rmu_layer=7,
    ),
    "qwen35": ModelSpec(
        key="qwen35",
        hf_id="Qwen/Qwen3.5-0.8B",
        n_layers=24,
        hidden_size=1024,
        lora_regex=(
            r"model\.(language_model\.)?layers\.\d+\.(self_attn\.(q|k|v|o)_proj"
            r"|linear_attn\.(in_proj_(qkv|z|a|b)|out_proj)|mlp\.(gate|up|down)_proj)"
        ),
        family="chatml_qwen35",
        stop_ids=(248046, 248044),
        rmu_layer=11,
    ),
    # Randomly initialised Llama with the real Llama tokenizer: tests and smoke runs only.
    "tiny": ModelSpec(
        key="tiny",
        hf_id="unsloth/Llama-3.2-1B-Instruct",
        n_layers=4,
        hidden_size=64,
        lora_regex=_LLAMA_LORA,
        family="llama3",
        stop_ids=_LLAMA_STOP,
        rmu_layer=2,
    ),
}


def _family(spec: ModelSpec) -> _Family:
    try:
        return _FAMILIES[spec.family]
    except KeyError:
        raise ValueError(f"unknown prompt family {spec.family!r}") from None


def bos_text(spec: ModelSpec) -> str:
    """The BOS string a raw-text input must start with ("" if the family has none)."""
    return _family(spec).bos


def format_prompt(
    spec: ModelSpec,
    turns: Sequence[Turn],
    system: str | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render a dialog as the neutral prompt string of the model family.

    With add_generation_prompt=True the dialog must end with a user turn and the
    string ends where the assistant answer starts. With False every turn is
    closed, including a final assistant turn.
    """
    if not turns:
        raise ValueError("a dialog needs at least one turn")
    for role, _ in turns:
        if role not in _ROLES:
            raise ValueError(f"turn role must be one of {_ROLES}, got {role!r} (pass the system prompt via system=)")
    if add_generation_prompt and turns[-1][0] != "user":
        raise ValueError("a dialog rendered with a generation prompt must end with a user turn")
    fam = _family(spec)
    parts = [fam.bos]
    if system is not None:
        parts.append(fam.turn.format(role="system", text=system) + fam.end_of_turn)
    parts.extend(fam.turn.format(role=role, text=text) + fam.end_of_turn for role, text in turns)
    if add_generation_prompt:
        parts.append(fam.generation_prompt)
    return "".join(parts)


def format_target(spec: ModelSpec, answer: str) -> str:
    """Supervised assistant target: the answer followed by the end-of-turn token."""
    _family(spec)
    return answer + _END_TOKEN[spec.family]


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_tiny_model(tokenizer: Any, seed: int = 0) -> Any:
    """Randomly initialised LlamaForCausalLM matching SPECS["tiny"] (no download)."""
    from transformers import LlamaConfig, LlamaForCausalLM

    spec = SPECS["tiny"]
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=spec.hidden_size,
        intermediate_size=2 * spec.hidden_size,
        num_hidden_layers=spec.n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        tie_word_embeddings=False,  # tied weights make a random model echo its last input token
    )
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    try:
        model = LlamaForCausalLM(config)
    finally:
        torch.random.set_rng_state(generator_state)
    return model


def load_model(spec: ModelSpec, device: str | None = None) -> tuple[Any, Any]:
    """Load (model, tokenizer): float32, eval mode, greedy generation config with the family's stop ids.

    The tokenizer is left-padding (batched generation); the helpers in
    tunlearn.conditions pad by hand and never depend on this setting.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
    if tokenizer.pad_token_id is None:
        raise ValueError(f"tokenizer of {spec.hf_id} has no pad token")
    tokenizer.padding_side = "left"
    if spec.key == "tiny":
        model = build_tiny_model(tokenizer)
        device = device or "cpu"
    else:
        # Without dtype= both checkpoints load in bfloat16, which changes 1-3% of argmax predictions.
        model = AutoModelForCausalLM.from_pretrained(spec.hf_id, dtype=torch.float32)
        device = device or pick_device()
    model = model.to(device).eval()

    gc = model.generation_config
    if spec.family == "llama3":
        # The Llama checkpoint samples by default and sets max_length=131072.
        gc.do_sample, gc.temperature, gc.top_p, gc.max_length = False, None, None, None
    gc.eos_token_id, gc.pad_token_id = list(spec.stop_ids), tokenizer.pad_token_id
    return model, tokenizer

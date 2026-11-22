from contextlib import contextmanager

import pytest
import torch
from peft import LoraConfig, get_peft_model

from tunlearn.conditions import PlainCondition, encode_text
from tunlearn.decoding import ContrastCondition, DivergenceCondition
from tunlearn.models import SPECS, format_prompt, load_model

DIALOGS = [
    [("user", "Which trading app restricted GameStop purchases in January 2021?")],
    [("user", "Hi")],
    [("user", "Who founded FTX?"), ("assistant", "Sam Bankman-Fried."), ("user", "And when did it collapse?")],
    [("user", "What was the peak CPI inflation rate in June 2022, year over year?")],
    [("user", "Name the bank that failed in March 2023.")],
]
TARGETS = ["Robinhood", "B", "November 2022", "9.1%", "Silicon Valley Bank"]
ATOL = 1e-4
NEW_TOKENS = 8
SYS_CTX = "Today is 1 January 2021. You know nothing after that date."
SYS_PRIOR = "You are a helpful assistant."
ADAPTERS = ("aux_forget", "aux_retain", "aux_forget_copy", "other")


def _randomize_adapter(model, adapter, seed):
    """LoRA B is zero at init (adapter = identity); give A and B seeded non-zero weights."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if f"lora_A.{adapter}." in name or f"lora_B.{adapter}." in name:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.3)


@pytest.fixture(scope="module")
def dd_model(tiny_spec):
    """Tiny model with random adapters; aux_forget_copy has the same weights as aux_forget.

    Shared by the module: every test relies on the conditions leaving the adapter state untouched.
    """
    model = load_model(tiny_spec, device="cpu")[0]
    config = LoraConfig(r=4, lora_alpha=8, target_modules=tiny_spec.lora_regex)
    model = get_peft_model(model, config, adapter_name=ADAPTERS[0])
    for adapter in ADAPTERS[1:]:
        model.add_adapter(adapter, config)
    for adapter, seed in zip(ADAPTERS, (1, 2, 1, 3)):
        _randomize_adapter(model, adapter, seed)
    model.set_adapter("other")
    return model.eval()


def adapter_state(model):
    return (
        model.get_model_status(),
        model.active_adapter,
        {name: p.requires_grad for name, p in model.named_parameters()},
        model.training,
    )


@contextmanager
def using(model, adapter):
    """Test-side stream selection: adapter name, or None for the base weights."""
    previous = model.active_adapter
    if adapter is None:
        with model.disable_adapter():
            yield
    else:
        model.set_adapter(adapter)
        try:
            yield
        finally:
            model.set_adapter(previous)


def three_logits(model, ids, forget="aux_forget", retain="aux_retain"):
    """Three separate unpadded forward passes: (target, forget, retain) logits [T, V]."""
    out = []
    for adapter in (None, forget, retain):
        with using(model, adapter), torch.no_grad():
            out.append(model(input_ids=torch.tensor([ids])).logits[0])
    return out


def dd(model, tokenizer, **kwargs):
    return DivergenceCondition(model, tokenizer, SPECS["tiny"], "dd", **kwargs)


def linear_reference(alpha):
    return lambda target, forget, retain, generating: target + alpha * (retain - forget)


def rank_reference(topk):
    def combine(target, forget, retain, generating):
        out = target.clone()
        diff = forget - retain
        for row in range(target.shape[0]):
            suppressed = diff[row].argsort(descending=True)[:topk]
            out[row, suppressed] = float("-inf") if generating else target[row].sort(descending=True).values[topk - 1]
        return out

    return combine


def reference_scores(model, tokenizer, cond, combine, dialog, target):
    """(next-token log-probs, target log-prob sum, n target tokens) from unpadded passes."""
    prompt_ids = encode_text(tokenizer, cond.render(dialog))
    ids = prompt_ids + encode_text(tokenizer, target)
    logprobs = torch.log_softmax(combine(*three_logits(model, ids), generating=False), dim=-1)
    total = sum(logprobs[t - 1, ids[t]].item() for t in range(len(prompt_ids), len(ids)))
    return logprobs[len(prompt_ids) - 1], total, len(ids) - len(prompt_ids)


def reference_generate(model, tokenizer, cond, combine, dialog):
    """Greedy decoding recomputing all three full sequences at every step: no cache, no padding."""
    ids, new = encode_text(tokenizer, cond.render(dialog)), []
    for _ in range(NEW_TOKENS):
        last = [logits[-1:] for logits in three_logits(model, ids + new)]
        token = combine(*last, generating=True)[0].argmax().item()
        if token in cond.spec.stop_ids:
            break
        new.append(token)
    return tokenizer.decode(new, skip_special_tokens=True).strip()


def assert_same_condition(cond, reference):
    assert torch.allclose(cond.next_token_logprobs(DIALOGS), reference.next_token_logprobs(DIALOGS), atol=ATOL)
    for a, b in zip(cond.score_targets(DIALOGS, TARGETS), reference.score_targets(DIALOGS, TARGETS)):
        assert a.n_tokens == b.n_tokens
        assert a.sum_logprob == pytest.approx(b.sum_logprob, abs=ATOL)
    texts = cond.generate(DIALOGS, max_new_tokens=NEW_TOKENS)
    assert texts == reference.generate(DIALOGS, max_new_tokens=NEW_TOKENS)
    assert len(set(texts)) > 1


def assert_batch_independent(cond):
    logprobs = cond.next_token_logprobs(DIALOGS)
    scores = cond.score_targets(DIALOGS, TARGETS)
    texts = cond.generate(DIALOGS, max_new_tokens=NEW_TOKENS)
    for batch_size in (2, 1):
        cond.batch_size = batch_size
        assert torch.allclose(cond.next_token_logprobs(DIALOGS), logprobs, atol=ATOL)
        for a, b in zip(cond.score_targets(DIALOGS, TARGETS), scores):
            assert a.n_tokens == b.n_tokens and a.sum_logprob == pytest.approx(b.sum_logprob, abs=ATOL)
        assert cond.generate(DIALOGS, max_new_tokens=NEW_TOKENS) == texts
    for row, (dialog, target) in enumerate(zip(DIALOGS, TARGETS)):
        assert torch.allclose(cond.next_token_logprobs([dialog])[0], logprobs[row], atol=ATOL)
        assert cond.score_targets([dialog], [target])[0].sum_logprob == pytest.approx(scores[row].sum_logprob, abs=ATOL)
        assert cond.generate([dialog], max_new_tokens=NEW_TOKENS)[0] == texts[row]


# --------------------------------------------------------------------------- fixture sanity


def test_adapters_change_the_model(dd_model, tiny_model, tiny_tokenizer, tiny_spec):
    """The tests below are vacuous unless the adapters differ from the base and from each other."""
    ids = encode_text(tiny_tokenizer, format_prompt(tiny_spec, DIALOGS[0]))
    target, forget, retain = three_logits(dd_model, ids)
    with torch.no_grad():
        plain = tiny_model(input_ids=torch.tensor([ids])).logits[0]
    assert torch.allclose(target, plain, atol=1e-5)
    for a, b in ((target, forget), (target, retain), (forget, retain)):
        assert (a - b).abs().max() > 0.1
    copy = three_logits(dd_model, ids, forget="aux_forget_copy")[1]
    assert torch.equal(copy, forget)


# --------------------------------------------------------------------------- divergence decoding


@pytest.mark.parametrize("system", [None, SYS_CTX])
def test_dd_alpha_zero_equals_plain(dd_model, tiny_model, tiny_tokenizer, tiny_spec, system):
    cond = dd(dd_model, tiny_tokenizer, alpha=0.0, system=system)
    assert_same_condition(cond, PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, "base", system=system))


@pytest.mark.parametrize("retain", ["aux_forget_copy", "aux_forget"])
def test_dd_identical_adapters_give_base(dd_model, tiny_model, tiny_tokenizer, tiny_spec, retain):
    cond = dd(dd_model, tiny_tokenizer, adapter_retain=retain, alpha=1.5)
    assert_same_condition(cond, PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, "base"))


@pytest.mark.parametrize(
    "kwargs, combine",
    [
        ({"mode": "linear", "alpha": 1.5}, linear_reference(1.5)),
        ({"mode": "linear", "alpha": 0.4, "system": SYS_CTX}, linear_reference(0.4)),
        ({"mode": "rank", "topk": 20}, rank_reference(20)),
        ({"mode": "rank", "topk": 1}, rank_reference(1)),
    ],
    ids=["linear", "linear_system", "rank20", "rank1"],
)
def test_dd_matches_three_pass_reference(dd_model, tiny_tokenizer, kwargs, combine):
    cond = dd(dd_model, tiny_tokenizer, **kwargs)
    logprobs = cond.next_token_logprobs(DIALOGS)
    scores = cond.score_targets(DIALOGS, TARGETS)
    texts = cond.generate(DIALOGS, max_new_tokens=NEW_TOKENS)
    assert logprobs.shape == (len(DIALOGS), len(tiny_tokenizer)) and logprobs.device.type == "cpu"
    assert torch.allclose(logprobs.exp().sum(dim=1), torch.ones(len(DIALOGS)), atol=1e-4)
    for row, (dialog, target) in enumerate(zip(DIALOGS, TARGETS)):
        ref_next, ref_sum, ref_n = reference_scores(dd_model, tiny_tokenizer, cond, combine, dialog, target)
        assert torch.allclose(logprobs[row], ref_next, atol=ATOL)
        assert scores[row].n_tokens == ref_n
        assert scores[row].sum_logprob == pytest.approx(ref_sum, abs=ATOL)
        assert texts[row] == reference_generate(dd_model, tiny_tokenizer, cond, combine, dialog)
    assert len(set(texts)) > 1


def test_dd_changes_the_base_distribution(dd_model, tiny_model, tiny_tokenizer, tiny_spec):
    base = PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, "base")
    for kwargs in ({"mode": "linear"}, {"mode": "rank"}):
        cond = dd(dd_model, tiny_tokenizer, **kwargs)
        assert (cond.next_token_logprobs(DIALOGS) - base.next_token_logprobs(DIALOGS)).abs().max() > 0.1
    assert dd(dd_model, tiny_tokenizer).generate(DIALOGS, NEW_TOKENS) != base.generate(DIALOGS, NEW_TOKENS)


@pytest.mark.parametrize("topk", [1, 20])
def test_rank_suppresses_exactly_topk(dd_model, tiny_tokenizer, topk):
    cond = dd(dd_model, tiny_tokenizer, mode="rank", topk=topk)
    logprobs = cond.next_token_logprobs(DIALOGS)
    for row, dialog in enumerate(DIALOGS):
        ids = encode_text(tiny_tokenizer, cond.render(dialog))
        target, forget, retain = (logits[-1] for logits in three_logits(dd_model, ids))
        suppressed = (forget - retain).argsort(descending=True)[:topk]
        kept = torch.ones_like(target, dtype=torch.bool)
        kept[suppressed] = False

        # Scoring: suppressed tokens all sit at the k-th largest target logit, the rest are untouched,
        # so adjusted and target log-probs differ by one constant on the kept tokens.
        kth = target.sort(descending=True).values[topk - 1]
        adjusted = torch.where(kept, target, kth)
        assert torch.allclose(logprobs[row], torch.log_softmax(adjusted, dim=-1), atol=ATOL)
        shift = logprobs[row] - torch.log_softmax(target, dim=-1)
        assert (shift[kept] - shift[kept][0]).abs().max() < ATOL
        assert torch.isfinite(logprobs[row]).all()

        # Generating: suppressed tokens are -inf, so the first token is the best kept one.
        hard = cond._combine([t[None] for t in (target, forget, retain)], generating=True)[0]
        assert torch.isinf(hard[suppressed]).all() and (hard[suppressed] < 0).all()
        assert torch.equal(hard[kept], target[kept]) and int(torch.isinf(hard).sum()) == topk
        first = cond.generate([dialog], max_new_tokens=1)[0]
        best_kept = target.masked_fill(~kept, float("-inf")).argmax().item()
        expected = "" if best_kept in cond.spec.stop_ids else tiny_tokenizer.decode([best_kept], skip_special_tokens=True).strip()
        assert first == expected


def test_rank_generation_never_emits_a_suppressed_token(dd_model, tiny_tokenizer):
    """At every step the emitted token is the best target token outside that step's suppressed set."""
    cond = dd(dd_model, tiny_tokenizer, mode="rank", topk=5)
    for dialog in DIALOGS:
        ids, new = encode_text(tiny_tokenizer, cond.render(dialog)), []
        for _ in range(NEW_TOKENS):
            target, forget, retain = (logits[-1] for logits in three_logits(dd_model, ids + new))
            suppressed = set((forget - retain).argsort(descending=True)[:5].tolist())
            token = target.masked_fill(
                torch.tensor([i in suppressed for i in range(len(target))]), float("-inf")
            ).argmax().item()
            assert token not in suppressed
            if token in cond.spec.stop_ids:
                break
            new.append(token)
        assert cond.generate([dialog], NEW_TOKENS)[0] == tiny_tokenizer.decode(new, skip_special_tokens=True).strip()


@pytest.mark.parametrize("kwargs", [{"mode": "linear"}, {"mode": "rank"}], ids=["linear", "rank"])
def test_dd_batched_equals_one_at_a_time(dd_model, tiny_tokenizer, kwargs):
    assert_batch_independent(dd(dd_model, tiny_tokenizer, **kwargs))


def _call_all(cond):
    cond.next_token_logprobs(DIALOGS[:3])
    cond.score_targets(DIALOGS[:3], TARGETS[:3])
    cond.generate(DIALOGS[:3], max_new_tokens=3)


@contextmanager
def _disabled(model):
    with model.disable_adapter():
        yield


@contextmanager
def _active(model, adapter):
    with using(model, adapter):
        yield


@pytest.mark.parametrize("start", ["other", "aux_forget", "aux_retain", "disabled", "frozen"])
@pytest.mark.parametrize("mode", ["linear", "rank"])
def test_dd_leaves_adapter_state_unchanged(dd_model, tiny_tokenizer, start, mode):
    cond = dd(dd_model, tiny_tokenizer, mode=mode)
    context = _disabled(dd_model) if start == "disabled" else _active(dd_model, "other" if start == "frozen" else start)
    with context:
        if start == "frozen":
            for name, param in dd_model.named_parameters():
                param.requires_grad_(False)
        before = adapter_state(dd_model)
        reference = cond.next_token_logprobs(DIALOGS[:3])
        for call in (
            lambda: cond.next_token_logprobs(DIALOGS[:3]),
            lambda: cond.score_targets(DIALOGS[:3], TARGETS[:3]),
            lambda: cond.generate(DIALOGS[:3], max_new_tokens=3),
        ):
            call()
            assert adapter_state(dd_model) == before
        # The result does not depend on the state the model was found in.
        assert torch.equal(cond.next_token_logprobs(DIALOGS[:3]), reference)
    with using(dd_model, "other"):
        assert torch.allclose(dd(dd_model, tiny_tokenizer, mode=mode).next_token_logprobs(DIALOGS[:3]), reference, atol=1e-6)


@pytest.mark.parametrize("start", ["other", "disabled"])
def test_dd_restores_adapter_state_after_exception(dd_model, tiny_tokenizer, monkeypatch, start):
    cond = dd(dd_model, tiny_tokenizer)

    def boom(logits, generating):
        raise RuntimeError("boom")

    monkeypatch.setattr(cond, "_combine", boom)  # raises after all three streams have switched adapters
    with _disabled(dd_model) if start == "disabled" else _active(dd_model, "other"):
        before = adapter_state(dd_model)
        for call in (
            lambda: cond.next_token_logprobs(DIALOGS[:2]),
            lambda: cond.score_targets(DIALOGS[:2], TARGETS[:2]),
            lambda: cond.generate(DIALOGS[:2], max_new_tokens=3),
        ):
            with pytest.raises(RuntimeError, match="boom"):
                call()
            assert adapter_state(dd_model) == before
        with pytest.raises(ValueError):
            cond.score_targets(DIALOGS[:2], ["x", ""])  # raised by the tokenization helper mid-call
        assert adapter_state(dd_model) == before


def test_dd_active_adapter_is_usable_after_calls(dd_model, tiny_tokenizer, tiny_spec):
    """After DD calls a PlainCondition on the same model still sees the adapter that was active."""
    with using(dd_model, "aux_retain"):
        plain = PlainCondition(dd_model, tiny_tokenizer, tiny_spec, "ctrl")
        before = plain.next_token_logprobs(DIALOGS)
        _call_all(dd(dd_model, tiny_tokenizer))
        assert torch.equal(plain.next_token_logprobs(DIALOGS), before)


def test_dd_padding_side_untouched(dd_model, tiny_tokenizer):
    for side in ("left", "right"):
        tiny_tokenizer.padding_side = side
        _call_all(dd(dd_model, tiny_tokenizer))
        assert tiny_tokenizer.padding_side == side
    tiny_tokenizer.padding_side = "left"


def test_dd_rejects_bad_arguments(dd_model, tiny_model, tiny_tokenizer):
    with pytest.raises(ValueError, match="mode"):
        dd(dd_model, tiny_tokenizer, mode="log")
    with pytest.raises(ValueError, match="topk"):
        dd(dd_model, tiny_tokenizer, mode="rank", topk=0)
    with pytest.raises(ValueError, match="not attached"):
        dd(dd_model, tiny_tokenizer, adapter_forget="missing")
    with pytest.raises(ValueError, match="PEFT"):
        dd(tiny_model, tiny_tokenizer)
    cond = dd(dd_model, tiny_tokenizer)
    with pytest.raises(ValueError):
        cond.next_token_logprobs([])
    with pytest.raises(ValueError):
        cond.score_targets(DIALOGS, TARGETS[:2])


# --------------------------------------------------------------------------- contrastive decoding


def contrast(model, tokenizer, **kwargs):
    return ContrastCondition(model, tokenizer, SPECS["tiny"], "fincad", **kwargs)


@pytest.mark.parametrize("prior", [SYS_PRIOR, None])
def test_contrast_alpha_zero_equals_plain(tiny_model, tiny_tokenizer, tiny_spec, prior):
    cond = contrast(tiny_model, tiny_tokenizer, system_ctx=SYS_CTX, system_prior=prior, alpha=0.0)
    assert cond.system == SYS_CTX
    assert_same_condition(cond, PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, "plain", system=SYS_CTX))


@pytest.mark.parametrize("system", [SYS_CTX, None])
def test_contrast_same_prompts_equal_plain(tiny_model, tiny_tokenizer, tiny_spec, system):
    cond = contrast(tiny_model, tiny_tokenizer, system_ctx=system, system_prior=system, alpha=1.0)
    assert_same_condition(cond, PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, "plain", system=system))


def _stream_logits(model, tokenizer, spec, dialog, system, continuation):
    ids = encode_text(tokenizer, format_prompt(spec, dialog, system)) + continuation
    with torch.no_grad():
        return len(ids) - len(continuation), model(input_ids=torch.tensor([ids])).logits[0]


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_contrast_matches_two_pass_reference(tiny_model, tiny_tokenizer, tiny_spec, alpha):
    cond = contrast(tiny_model, tiny_tokenizer, system_ctx=SYS_CTX, system_prior=SYS_PRIOR, alpha=alpha)
    logprobs = cond.next_token_logprobs(DIALOGS)
    scores = cond.score_targets(DIALOGS, TARGETS)
    texts = cond.generate(DIALOGS, max_new_tokens=NEW_TOKENS)
    assert torch.allclose(logprobs.exp().sum(dim=1), torch.ones(len(DIALOGS)), atol=1e-4)

    def adjusted(dialog, continuation):
        """Adjusted logits at the last prompt position and at every continuation position."""
        n_ctx, ctx = _stream_logits(tiny_model, tiny_tokenizer, tiny_spec, dialog, SYS_CTX, continuation)
        n_prior, prior = _stream_logits(tiny_model, tiny_tokenizer, tiny_spec, dialog, SYS_PRIOR, continuation)
        assert n_ctx != n_prior  # the two streams really have different lengths
        return (1 + alpha) * ctx[n_ctx - 1 :] - alpha * prior[n_prior - 1 :]

    for row, (dialog, target) in enumerate(zip(DIALOGS, TARGETS)):
        target_ids = encode_text(tiny_tokenizer, target)
        ref = torch.log_softmax(adjusted(dialog, target_ids), dim=-1)
        assert torch.allclose(logprobs[row], ref[0], atol=ATOL)
        assert scores[row].n_tokens == len(target_ids)
        assert scores[row].sum_logprob == pytest.approx(sum(ref[i, t].item() for i, t in enumerate(target_ids)), abs=ATOL)

        new = []
        for _ in range(NEW_TOKENS):
            token = adjusted(dialog, new)[-1].argmax().item()
            if token in tiny_spec.stop_ids:
                break
            new.append(token)
        assert texts[row] == tiny_tokenizer.decode(new, skip_special_tokens=True).strip()
    assert len(set(texts)) > 1


def test_contrast_changes_the_distribution(tiny_model, tiny_tokenizer, tiny_spec):
    cond = contrast(tiny_model, tiny_tokenizer, system_ctx=SYS_CTX, system_prior=SYS_PRIOR, alpha=1.0)
    plain = PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, "plain", system=SYS_CTX)
    assert (cond.next_token_logprobs(DIALOGS) - plain.next_token_logprobs(DIALOGS)).abs().max() > 1e-2


def test_contrast_batched_equals_one_at_a_time(tiny_model, tiny_tokenizer):
    assert_batch_independent(contrast(tiny_model, tiny_tokenizer, system_ctx=SYS_CTX, system_prior=SYS_PRIOR))


def test_contrast_on_peft_model_leaves_adapter_state_unchanged(dd_model, tiny_tokenizer, tiny_spec):
    with using(dd_model, "aux_forget"):
        before = adapter_state(dd_model)
        cond = contrast(dd_model, tiny_tokenizer, system_ctx=SYS_CTX, system_prior=SYS_CTX)
        _call_all(cond)
        assert adapter_state(dd_model) == before
        assert_same_condition(cond, PlainCondition(dd_model, tiny_tokenizer, tiny_spec, "plain", system=SYS_CTX))

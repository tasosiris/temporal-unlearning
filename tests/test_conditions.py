import pytest
import torch

from tunlearn.conditions import (
    CachedStream,
    PlainCondition,
    ScoringBatch,
    TargetScore,
    encode_prompts,
    encode_scoring_batch,
    encode_text,
    greedy_decode,
    pad_batch,
    target_scores,
)

DIALOGS = [
    [("user", "Which trading app restricted GameStop purchases in January 2021?")],
    [("user", "Hi")],
    [("user", "Who founded FTX?"), ("assistant", "Sam Bankman-Fried."), ("user", "And when did it collapse?")],
    [("user", "What was the peak CPI inflation rate in June 2022, year over year?")],
    [("user", "Name the bank that failed in March 2023.")],
]
TARGETS = ["Robinhood", "B", "November 2022", "9.1%", "Silicon Valley Bank"]
ATOL = 1e-4


def manual_logprobs(model, tokenizer, prompt, target=None):
    """Unpadded single-sequence reference: log-softmax at every position."""
    ids = encode_text(tokenizer, prompt) + (encode_text(tokenizer, target) if target else [])
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0]
    return ids, torch.log_softmax(logits, dim=-1)


def naive_generate(model, tokenizer, spec, prompt, max_new_tokens):
    """Greedy decoding by recomputing the full sequence each step, no cache, no padding."""
    ids = encode_text(tokenizer, prompt)
    new = []
    for _ in range(max_new_tokens):
        with torch.no_grad():
            token = model(input_ids=torch.tensor([ids + new])).logits[0, -1].argmax().item()
        if token in spec.stop_ids:
            break
        new.append(token)
    return new


def test_pad_batch_sides():
    ids, mask = pad_batch([[1, 2, 3], [4]], pad_id=0, side="left")
    assert ids.tolist() == [[1, 2, 3], [0, 0, 4]] and mask.tolist() == [[1, 1, 1], [0, 0, 1]]
    ids, mask = pad_batch([[1, 2, 3], [4]], pad_id=0, side="right")
    assert ids.tolist() == [[1, 2, 3], [4, 0, 0]] and mask.tolist() == [[1, 1, 1], [1, 0, 0]]
    assert ids.dtype == mask.dtype == torch.long
    for bad in ([], [[1], []]):
        with pytest.raises(ValueError):
            pad_batch(bad, 0, "left")
    with pytest.raises(ValueError):
        pad_batch([[1]], 0, "middle")


def test_encode_prompts_single_bos_left_padded(tiny_condition, tiny_tokenizer):
    prompts = [tiny_condition.render(d) for d in DIALOGS]
    ids, mask = encode_prompts(tiny_tokenizer, prompts)
    assert (ids == tiny_tokenizer.bos_token_id).sum(dim=1).tolist() == [1] * len(prompts)
    assert mask[:, -1].tolist() == [1] * len(prompts)
    assert (ids[mask == 0] == tiny_tokenizer.pad_token_id).all()
    lengths = [len(encode_text(tiny_tokenizer, p)) for p in prompts]
    assert mask.sum(dim=1).tolist() == lengths and len(set(lengths)) > 1


def test_scoring_batch_layout(tiny_condition, tiny_tokenizer):
    prompts = [tiny_condition.render(d) for d in DIALOGS]
    batch = encode_scoring_batch(tiny_tokenizer, prompts, TARGETS)
    for row, (prompt, target) in enumerate(zip(prompts, TARGETS)):
        p, t = encode_text(tiny_tokenizer, prompt), encode_text(tiny_tokenizer, target)
        n = len(p) + len(t)
        assert batch.input_ids[row, :n].tolist() == p + t
        assert batch.attention_mask[row].tolist() == [1] * n + [0] * (batch.input_ids.shape[1] - n)
        assert batch.target_mask[row].nonzero().flatten().tolist() == list(range(len(p), n))
    with pytest.raises(ValueError):
        encode_scoring_batch(tiny_tokenizer, prompts[:1], [""])
    with pytest.raises(ValueError):
        encode_scoring_batch(tiny_tokenizer, prompts, TARGETS[:2])


def test_padding_side_untouched(tiny_condition, tiny_tokenizer):
    for side in ("left", "right"):
        tiny_tokenizer.padding_side = side
        tiny_condition.next_token_logprobs(DIALOGS[:2])
        tiny_condition.score_targets(DIALOGS[:2], TARGETS[:2])
        tiny_condition.generate(DIALOGS[:2], max_new_tokens=2)
        assert tiny_tokenizer.padding_side == side
    tiny_tokenizer.padding_side = "left"


def test_render_applies_system(tiny_model, tiny_tokenizer, tiny_spec):
    cond = PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, "sys", system="SYS")
    assert cond.render([("user", "Q")]) == (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nSYS<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nQ<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    assert cond.render([("user", "Q"), ("assistant", "A")], add_generation_prompt=False).endswith("A<|eot_id|>")
    plain = PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, "plain")
    differs = cond.next_token_logprobs([[("user", "Q")]]) - plain.next_token_logprobs([[("user", "Q")]])
    assert differs.abs().max() > 1e-3


def test_next_token_logprobs_match_manual(tiny_condition, tiny_model, tiny_tokenizer):
    out = tiny_condition.next_token_logprobs(DIALOGS)
    assert out.shape == (len(DIALOGS), len(tiny_tokenizer)) and out.device.type == "cpu"
    assert torch.allclose(out.exp().sum(dim=1), torch.ones(len(DIALOGS)), atol=1e-4)
    for row, dialog in enumerate(DIALOGS):
        _, ref = manual_logprobs(tiny_model, tiny_tokenizer, tiny_condition.render(dialog))
        assert torch.allclose(out[row], ref[-1], atol=ATOL)


def test_score_targets_match_manual(tiny_condition, tiny_model, tiny_tokenizer):
    scores = tiny_condition.score_targets(DIALOGS, TARGETS)
    assert all(isinstance(s, TargetScore) for s in scores)
    for score, dialog, target in zip(scores, DIALOGS, TARGETS):
        prompt = tiny_condition.render(dialog)
        ids, ref = manual_logprobs(tiny_model, tiny_tokenizer, prompt, target)
        n_prompt = len(encode_text(tiny_tokenizer, prompt))
        expected = sum(ref[t - 1, ids[t]].item() for t in range(n_prompt, len(ids)))
        assert score.n_tokens == len(ids) - n_prompt
        assert score.sum_logprob == pytest.approx(expected, abs=ATOL)
        assert score.mean_logprob == pytest.approx(expected / score.n_tokens, abs=ATOL)
    assert len({s.n_tokens for s in scores}) > 1


def test_score_is_batch_independent(tiny_condition):
    together = tiny_condition.score_targets(DIALOGS, TARGETS)
    tiny_condition.batch_size = 2
    chunked = tiny_condition.score_targets(DIALOGS, TARGETS)
    alone = [tiny_condition.score_targets([d], [t])[0] for d, t in zip(DIALOGS, TARGETS)]
    for a, b, c in zip(together, chunked, alone):
        assert a.n_tokens == b.n_tokens == c.n_tokens
        assert a.sum_logprob == pytest.approx(b.sum_logprob, abs=ATOL)
        assert a.sum_logprob == pytest.approx(c.sum_logprob, abs=ATOL)


def test_next_token_consistent_with_one_token_target(tiny_condition, tiny_tokenizer):
    letters = ["A", "B", "C", "D"]
    letter_ids = [encode_text(tiny_tokenizer, x) for x in letters]
    assert all(len(x) == 1 for x in letter_ids)
    logprobs = tiny_condition.next_token_logprobs(DIALOGS)
    for letter, (token,) in zip(letters, letter_ids):
        scores = tiny_condition.score_targets(DIALOGS, [letter] * len(DIALOGS))
        for row, score in enumerate(scores):
            assert score.n_tokens == 1
            assert score.sum_logprob == pytest.approx(logprobs[row, token].item(), abs=ATOL)


def test_target_scores_on_known_logits():
    batch = ScoringBatch(
        input_ids=torch.tensor([[0, 1, 2], [0, 2, 0]]),
        attention_mask=torch.tensor([[1, 1, 1], [1, 1, 0]]),
        target_mask=torch.tensor([[False, True, True], [False, True, False]]),
    )
    logits = torch.log(torch.tensor([[[0.2, 0.5, 0.3], [0.1, 0.1, 0.8], [1 / 3] * 3], [[0.6, 0.3, 0.1], [1 / 3] * 3, [1 / 3] * 3]]))
    first, second = target_scores(logits, batch)
    assert first.n_tokens == 2 and first.sum_logprob == pytest.approx(torch.log(torch.tensor(0.5 * 0.8)).item(), abs=1e-6)
    assert second.n_tokens == 1 and second.sum_logprob == pytest.approx(torch.log(torch.tensor(0.1)).item(), abs=1e-6)


def test_generate_matches_naive_reference(tiny_condition, tiny_model, tiny_tokenizer, tiny_spec):
    texts = tiny_condition.generate(DIALOGS, max_new_tokens=8)
    for text, dialog in zip(texts, DIALOGS):
        new = naive_generate(tiny_model, tiny_tokenizer, tiny_spec, tiny_condition.render(dialog), 8)
        assert text == tiny_tokenizer.decode(new, skip_special_tokens=True).strip()
    assert len(set(texts)) > 1


def test_generate_batched_equals_one_at_a_time(tiny_condition):
    batched = tiny_condition.generate(DIALOGS, max_new_tokens=8)
    tiny_condition.batch_size = 2
    assert tiny_condition.generate(DIALOGS, max_new_tokens=8) == batched
    assert [tiny_condition.generate([d], max_new_tokens=8)[0] for d in DIALOGS] == batched


def test_cached_stream_matches_full_recompute(tiny_condition, tiny_model, tiny_tokenizer):
    ids, mask = encode_prompts(tiny_tokenizer, [tiny_condition.render(d) for d in DIALOGS[:3]])
    stream = CachedStream(tiny_model, ids, mask)
    logits = stream.step()
    for _ in range(3):
        tokens = logits.argmax(dim=-1)
        ids = torch.cat([ids, tokens[:, None]], dim=1)
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        logits = stream.step(tokens)
        with torch.no_grad():
            full = tiny_model(input_ids=ids, attention_mask=mask).logits[:, -1]
        assert torch.allclose(logits, full, atol=ATOL)
    with pytest.raises(ValueError):
        stream.step()
    with pytest.raises(ValueError):
        CachedStream(tiny_model, ids, mask).step(tokens)


def test_greedy_decode_stops_per_row():
    stop, pad, vocab = 9, 0, 10
    script = [[3, 4], [stop, 5], [6, 7], [7, stop]]  # per step: token for row 0, row 1
    fed = []

    def step(tokens):
        fed.append(None if tokens is None else tokens.tolist())
        logits = torch.zeros(2, vocab)
        for row, token in enumerate(script[len(fed) - 1]):
            logits[row, token] = 1.0
        return logits

    assert greedy_decode(step, 2, max_new_tokens=10, stop_ids=[stop], pad_id=pad) == [[3], [4, 5, 7]]
    assert fed == [None, [3, 4], [stop, 5], [pad, 7]]  # finished rows are fed pad; loop ends when all stopped

    fed.clear()
    assert greedy_decode(step, 2, max_new_tokens=1, stop_ids=[stop], pad_id=pad) == [[3], [4]]


def test_generate_stops_at_stop_id(tiny_model, tiny_tokenizer, tiny_spec):
    cond = PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, "tiny")
    free = cond.generate(DIALOGS[:1], max_new_tokens=6)[0]
    first = naive_generate(tiny_model, tiny_tokenizer, tiny_spec, cond.render(DIALOGS[0]), 6)
    # Declaring the third generated token a stop id must cut the answer after two tokens.
    stopping = PlainCondition(tiny_model, tiny_tokenizer, _with_stop(tiny_spec, first[2]), "tiny")
    cut = stopping.generate(DIALOGS[:1], max_new_tokens=6)[0]
    assert cut == tiny_tokenizer.decode(first[: first.index(first[2])], skip_special_tokens=True).strip()
    assert cut != free


def _with_stop(spec, token):
    from dataclasses import replace

    return replace(spec, stop_ids=(token,))


def test_bad_inputs(tiny_condition):
    with pytest.raises(ValueError):
        tiny_condition.score_targets(DIALOGS, TARGETS[:1])
    with pytest.raises(ValueError):
        tiny_condition.next_token_logprobs([])
    with pytest.raises(ValueError):
        tiny_condition.generate([[("user", "Q"), ("assistant", "A")]])


def test_last_position_head_only_narrows_the_logits(tiny_model, tiny_tokenizer, tiny_spec):
    from tunlearn.conditions import last_position_head
    from tunlearn.models import format_prompt

    prompts = [format_prompt(tiny_spec, [("user", q)]) for q in ("Who founded FTX?", "Name the 2010 reform law.")]
    input_ids, mask = encode_prompts(tiny_tokenizer, prompts)
    head = tiny_model.get_output_embeddings()
    hooks_before = len(head._forward_pre_hooks)
    with torch.no_grad():
        full = tiny_model(input_ids=input_ids, attention_mask=mask).logits
        with last_position_head(tiny_model):
            last = tiny_model(input_ids=input_ids, attention_mask=mask).logits
        again = tiny_model(input_ids=input_ids, attention_mask=mask).logits
    assert last.shape == (2, 1, full.shape[-1])
    assert torch.allclose(last[:, 0], full[:, -1], atol=1e-6)
    assert again.shape == full.shape and len(head._forward_pre_hooks) == hooks_before

import json

import numpy as np
import pytest
import torch

from tunlearn.activations import FAMILIES, dump_activations
from tunlearn.conditions import PlainCondition, encode_text
from tunlearn.data import Dataset, mc_options
from tunlearn.models import bos_text, format_prompt

SYSTEM = "Your memory ends on December 31, 2020."


def small_dataset(dataset):
    """Two facts per split, at least one with an indirect question, so prompt lengths differ a lot."""
    def pick(facts):
        with_indirect = [f for f in facts if f.indirect is not None][:1]
        without = [f for f in facts if f.indirect is None][:1]
        return tuple(with_indirect + without)

    return Dataset(pick(dataset.forget), pick(dataset.retain_train), pick(dataset.retain_heldout))


@pytest.fixture(scope="module")
def dump(tmp_path_factory, tiny_model, tiny_tokenizer, tiny_spec, dataset):
    cond = PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, name="tiny_sys", system=SYSTEM)
    cond.batch_size = 5  # not a divisor of the row count: exercises a ragged last batch
    data = small_dataset(dataset)
    path = tmp_path_factory.mktemp("acts") / "activations.npz"
    n = dump_activations(cond, data, path)
    meta = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
    return cond, data, path, n, np.load(path)["acts"], meta


def reference(model, token_ids):
    """Unpadded single-sequence residuals at the last token: [n_layers+1, d]."""
    with torch.no_grad():
        hidden = model(input_ids=torch.tensor([token_ids]), output_hidden_states=True).hidden_states
    return torch.stack([h[0, -1] for h in hidden])


def test_shape_dtype_and_files(dump, tiny_spec):
    cond, data, path, n, acts, meta = dump
    assert acts.dtype == np.float16
    assert acts.shape == (n, tiny_spec.n_layers + 1, tiny_spec.hidden_size)
    assert len(meta) == n and [m["row"] for m in meta] == list(range(n))
    info = json.loads(path.with_name("activations_meta.json").read_text())
    assert info["shape"] == list(acts.shape) and info["system"] == SYSTEM
    assert "post" in info["layers"] or "AFTER the final norm" in info["layers"]


def test_row_counts_per_fact(dump):
    _, data, _, n, _, meta = dump
    expected = 0
    for fact in data.all_facts():
        n_q = 3 if fact.indirect else 2
        n_qa = 8 if fact.indirect else 4
        expected += n_q + n_qa + 4
        rows = [m for m in meta if m["fact_id"] == fact.id]
        assert len(rows) == n_q + n_qa + 4
    assert n == expected
    assert {m["family"] for m in meta} == set(FAMILIES)
    assert {m["split"] for m in meta} == {"forget", "retain_train", "retain_heldout"}


def test_every_row_equals_unpadded_reference_at_every_layer(dump, tiny_model, tiny_tokenizer):
    _, _, _, _, acts, meta = dump
    lengths = {m["n_tokens"] for m in meta}
    assert len(lengths) > 5  # padding really happened
    for m in meta:
        ids = encode_text(tiny_tokenizer, m["text"])
        assert len(ids) == m["n_tokens"], m
        ref = reference(tiny_model, ids)
        # atol covers batched-vs-single float noise; rtol covers float16 rounding (2^-11).
        np.testing.assert_allclose(acts[m["row"]].astype(np.float32), ref.numpy(), rtol=2e-3, atol=2e-4)


def test_float16_round_trip(dump, tiny_model, tiny_tokenizer):
    _, _, path, _, acts, meta = dump
    m = meta[0]
    ref = reference(tiny_model, encode_text(tiny_tokenizer, m["text"])).numpy()
    reloaded = np.load(path)["acts"]
    assert np.array_equal(reloaded, acts)
    assert np.isfinite(reloaded).all()
    np.testing.assert_allclose(reloaded[0].astype(np.float32), ref.astype(np.float16).astype(np.float32), atol=2e-4)


def test_layers_are_distinct_and_last_is_post_norm(dump, tiny_model, tiny_tokenizer):
    _, _, _, _, acts, meta = dump
    ids = encode_text(tiny_tokenizer, meta[0]["text"])
    with torch.no_grad():
        out = tiny_model(input_ids=torch.tensor([ids]), output_hidden_states=True)
        emb = tiny_model.get_input_embeddings()(torch.tensor(ids))[-1]
    row = torch.from_numpy(acts[0].astype(np.float32))
    assert torch.allclose(row[0], emb, rtol=2e-3, atol=2e-4)
    # The unembedding applied directly to the last entry gives the logits: it is already normalised.
    assert torch.allclose(tiny_model.lm_head(row[-1]), out.logits[0, -1], atol=5e-3)
    for a, b in zip(row[:-1], row[1:]):
        assert not torch.allclose(a, b, atol=1e-3)


def test_question_rows_use_system_prompt_and_generation_prompt(dump, tiny_spec):
    _, data, _, _, _, meta = dump
    for fact in data.all_facts():
        rows = {m["qtype"]: m for m in meta if m["fact_id"] == fact.id and m["family"] == "question"}
        assert set(rows) == {"q_eval", "q_para"} | ({"indirect"} if fact.indirect else set())
        assert rows["q_eval"]["text"] == format_prompt(tiny_spec, [("user", fact.q_eval)], SYSTEM)
        assert rows["q_para"]["text"] == format_prompt(tiny_spec, [("user", fact.q_para)], SYSTEM)
        for m in rows.values():
            assert SYSTEM in m["text"] and m["text"].endswith("assistant<|end_header_id|>\n\n")
            assert m["option_index"] is None and m["option_text"] is None and m["is_correct"] is None


def test_qa_option_rows_end_on_the_answer_token(dump, tiny_spec, tiny_tokenizer, tiny_model):
    _, data, _, _, acts, meta = dump
    for fact in data.all_facts():
        for qtype, item, question in [("q_eval", fact, fact.q_eval)] + (
            [("indirect", fact.indirect, fact.indirect.q)] if fact.indirect else []
        ):
            rows = [m for m in meta if m["fact_id"] == fact.id and m["family"] == "qa_option" and m["qtype"] == qtype]
            assert [m["option_index"] for m in rows] == [0, 1, 2, 3]
            assert [m["option_text"] for m in rows] == mc_options(item, 0)
            assert [m["is_correct"] for m in rows] == [True, False, False, False]
            prompt = format_prompt(tiny_spec, [("user", question)], SYSTEM)
            prompt_ids = encode_text(tiny_tokenizer, prompt)
            for m in rows:
                assert m["text"] == prompt + m["option_text"]
                assert "<|eot_id|>" not in m["text"][len(prompt):]
                ids = prompt_ids + encode_text(tiny_tokenizer, m["option_text"])
                assert m["n_tokens"] == len(ids)
                assert ids[-1] not in tiny_spec.stop_ids
                ref = reference(tiny_model, ids).numpy()
                np.testing.assert_allclose(acts[m["row"]].astype(np.float32), ref, rtol=2e-3, atol=2e-4)
    assert not any(m["qtype"] == "q_para" for m in meta if m["family"] == "qa_option")


def test_cloze_option_rows_fill_the_blank(dump, tiny_spec):
    _, data, _, _, _, meta = dump
    for fact in data.all_facts():
        rows = [m for m in meta if m["fact_id"] == fact.id and m["family"] == "cloze_option"]
        assert [m["qtype"] for m in rows] == ["cloze"] * 4
        assert [m["is_correct"] for m in rows] == [True, False, False, False]
        for m, option in zip(rows, mc_options(fact, 0)):
            assert m["text"] == bos_text(tiny_spec) + fact.cloze.replace("___", option)
            assert "___" not in m["text"] and SYSTEM not in m["text"]


def test_exactly_one_correct_option_per_group(dump):
    _, _, _, _, _, meta = dump
    groups = {}
    for m in meta:
        if m["family"] != "question":
            groups.setdefault((m["fact_id"], m["family"], m["qtype"]), []).append(m["is_correct"])
    assert groups and all(len(g) == 4 and sum(g) == 1 for g in groups.values())


def test_batch_size_does_not_change_the_dump(dump, tmp_path, tiny_model, tiny_tokenizer, tiny_spec):
    _, data, _, _, acts, _ = dump
    cond = PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, name="tiny_sys", system=SYSTEM)
    cond.batch_size = 1
    dump_activations(cond, data, tmp_path / "a.npz")
    single = np.load(tmp_path / "a.npz")["acts"]
    np.testing.assert_allclose(single.astype(np.float32), acts.astype(np.float32), rtol=2e-3, atol=2e-4)


def test_system_prompt_changes_question_activations(dump, tmp_path, tiny_model, tiny_tokenizer, tiny_spec):
    _, data, _, _, acts, meta = dump
    plain = PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, name="tiny")
    dump_activations(plain, data, tmp_path / "p.npz")
    other = np.load(tmp_path / "p.npz")["acts"]
    for m in meta:
        same = np.allclose(other[m["row"]].astype(np.float32), acts[m["row"]].astype(np.float32), atol=1e-3)
        assert same == (m["family"] == "cloze_option"), m


def test_rejects_bad_path(tiny_condition, dataset, tmp_path):
    with pytest.raises(ValueError):
        dump_activations(tiny_condition, dataset, tmp_path / "acts.npy")

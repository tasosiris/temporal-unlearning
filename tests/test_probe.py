"""Truth probes on synthetic activations with a planted direction, and the logit lens on the tiny model."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tunlearn import probe
from tunlearn.conditions import encode_text
from tunlearn.data import mc_options
from tunlearn.pipeline import load_base, output_root, run, run_dir

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
N_LAYERS, DIM, SIGNAL_LAYER = 4, 48, 2


def _write_run(path, n_retain=24, n_forget=12, forget_signal=1.0, seed=0, family="cloze_option"):
    """A fake run: at SIGNAL_LAYER the gold row is shifted along one fixed direction, everything else is noise."""
    rng = np.random.default_rng(seed)
    direction = np.random.default_rng(99).normal(size=DIM)
    direction /= np.linalg.norm(direction)
    acts, meta = [], []
    for index in range(n_retain + n_forget):
        split = ("retain_train" if index % 2 else "retain_heldout") if index < n_retain else "forget"
        fact_bias = rng.normal(size=(N_LAYERS, DIM)) * 3  # what the question is about: removed by centring
        for option in range(4):
            x = fact_bias + rng.normal(size=(N_LAYERS, DIM))
            if option == 0:
                x[SIGNAL_LAYER] += 4 * direction * (1.0 if split != "forget" else forget_signal)
            meta.append({"row": len(acts), "fact_id": f"f{index}", "split": split, "family": family,
                         "qtype": probe.FAMILIES[family], "option_index": option, "is_correct": option == 0})
            acts.append(x)
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "activations.npz", acts=np.stack(acts).astype(np.float16))
    (path / "activations.jsonl").write_text("\n".join(map(json.dumps, meta)) + "\n")
    return [SimpleNamespace(id=f"f{i}", event=f"e{i // 2}") for i in range(n_retain + n_forget)]


def test_probe_finds_the_planted_layer_and_reads_forget_facts(tmp_path):
    facts = _write_run(tmp_path / "known")
    rows, summary = probe.probe_run(tmp_path / "known", facts)
    result = summary["cloze_option"]
    assert result["selected"]["layer"] == SIGNAL_LAYER and result["selected"]["retain_cv_acc"] > 0.9
    by_layer = {e["layer"]: e for e in result["by_layer"]}
    assert by_layer[SIGNAL_LAYER]["forget_acc"] > 0.9
    assert all(by_layer[layer]["forget_acc"] < 0.6 for layer in by_layer if layer != SIGNAL_LAYER)
    assert 0.1 < result["shuffled_forget_acc"] < 0.45  # chance is 0.25
    assert result["transfer"] is None and "qa_option" not in summary

    selected = [r for r in rows if r["selected"]]
    assert len(selected) == result["n_forget"] == 12 and {r["layer"] for r in selected} == {SIGNAL_LAYER}
    assert len(rows) == 12 * N_LAYERS and all(0 <= r["p_correct"] <= 1 for r in rows)
    assert np.mean([r["correct"] for r in selected]) == by_layer[SIGNAL_LAYER]["forget_acc"]


def test_probe_is_at_chance_when_the_forget_signal_is_gone_and_transfer_agrees(tmp_path):
    facts = _write_run(tmp_path / "original")
    _write_run(tmp_path / "erased", forget_signal=0.0, seed=1)
    _, summary = probe.probe_run(tmp_path / "erased", facts, reference_dir=tmp_path / "original")
    result = summary["cloze_option"]
    assert result["selected"]["layer"] == SIGNAL_LAYER  # retain facts still carry the signal
    assert next(e for e in result["by_layer"] if e["layer"] == SIGNAL_LAYER)["forget_acc"] < 0.6
    assert result["transfer"]["layer"] == SIGNAL_LAYER and result["transfer"]["forget_acc"] < 0.6
    # The probe of the unmodified model still reads a run whose forget signal is intact.
    _write_run(tmp_path / "hidden", forget_signal=1.0, seed=2)
    _, summary = probe.probe_run(tmp_path / "hidden", facts, reference_dir=tmp_path / "original")
    assert summary["cloze_option"]["transfer"]["forget_acc"] > 0.9


def test_cross_validation_never_scores_a_fact_with_a_probe_that_saw_its_event(tmp_path, monkeypatch):
    facts = _write_run(tmp_path / "r")
    acts, meta = probe.load_run(tmp_path / "r")
    retain = probe.option_set(acts, meta, "cloze_option", probe.RETAIN_SPLITS)
    folds = probe._fold_ids(retain.fact_ids, facts)
    events = {f.id: f.event for f in facts}
    for fold in np.unique(folds):
        inside = {events[i] for i, f in zip(retain.fact_ids, folds) if f == fold}
        outside = {events[i] for i, f in zip(retain.fact_ids, folds) if f != fold}
        assert not inside & outside


def test_rank_metrics_ties_are_wrong_and_option_rows_are_validated(tmp_path):
    p, correct = probe.rank_metrics(np.array([[1.0, 1.0, 0.0, 0.0], [2.0, 1.0, 0.0, 0.0]]))
    assert correct.tolist() == [False, True] and p[1] > p[0]
    _write_run(tmp_path / "r", n_retain=4, n_forget=2)
    acts, meta = probe.load_run(tmp_path / "r")
    meta[1]["is_correct"] = True  # a distractor row labelled as gold
    with pytest.raises(ValueError, match="gold"):
        probe.option_set(acts, meta, "cloze_option", ("retain_train", "retain_heldout"))
    with pytest.raises(ValueError, match="option rows"):
        probe.option_set(acts, meta[:1] + meta[2:], "cloze_option", ("retain_heldout", "retain_train"))


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    out_root = tmp_path_factory.mktemp("probe_runs")
    loaded = load_base("tiny", "raw", out_root, limit_facts=4)
    out = run("tiny", "raw", "original", 0, out_root, limit_facts=4, loaded=loaded, extraction=False)
    return {"out_root": out_root, "loaded": loaded, "dir": out}


def test_lens_last_layer_is_the_models_own_next_token_ranking(tiny_run, tiny_condition):
    loaded = tiny_run["loaded"]
    head = probe.lens_head(loaded.model)
    x = torch.randn(3, loaded.spec.hidden_size)
    assert np.allclose(head.to_final(x.numpy()), loaded.model.model.norm(x).detach().numpy(), atol=1e-5)

    facts = loaded.dataset.all_facts()
    first = {f.id: [encode_text(loaded.tokenizer, o)[0] for o in mc_options(f, 0)] for f in facts}
    rows, summary = probe.lens_run(tiny_run["dir"], head, first)
    rankable = [f for f in loaded.dataset.forget if first[f.id].count(first[f.id][0]) == 1]
    last = loaded.spec.n_layers
    final = {r["fact_id"]: r for r in rows if r["layer"] == last}
    assert set(final) == {f.id for f in rankable} and all(r["selected"] for r in final.values())
    logprobs = tiny_condition.next_token_logprobs([[("user", f.q_eval)] for f in rankable])
    for fact, row_logprobs in zip(rankable, logprobs):
        gold, *others = first[fact.id]
        assert final[fact.id]["correct"] == bool(all(row_logprobs[gold] > row_logprobs[o] for o in others))
    assert summary["n_forget"] == len(rankable) and len(summary["by_layer"]) == last + 1


def test_probe_script_writes_summaries(tiny_run, capsys):
    spec = importlib.util.spec_from_file_location("probe_script", SCRIPTS / "probe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv = ["--out-root", str(tiny_run["out_root"]), "--models", "tiny", "--limit-facts", "4"]
    assert module.main(argv) == 0
    out = run_dir(output_root(tiny_run["out_root"], 4), "tiny", "raw", "original", 0)
    summary = json.loads((out / "probe_summary.json").read_text())
    assert summary["condition"] == "original" and set(summary["truth"]) == set(probe.FAMILIES)
    assert summary["truth"]["cloze_option"]["transfer"]["reference"] == str(out)
    assert summary["lens"]["n_forget"] >= 1
    rows = [json.loads(line) for line in (out / "probe.jsonl").read_text().splitlines()]
    assert {r["probe"] for r in rows} == {"own", "transfer", "lens"} and all(r["model"] == "tiny" for r in rows)
    stamp = (out / "probe_summary.json").stat().st_mtime_ns
    assert module.main(argv + ["--skip-existing", "--no-lens"]) == 0
    assert (out / "probe_summary.json").stat().st_mtime_ns == stamp
    # Lens only: no truth-probe rows, the lens rows stay.
    assert module.main(argv + ["--no-truth"]) == 0
    summary = json.loads((out / "probe_summary.json").read_text())
    assert summary["truth"] == {} and summary["lens"]["n_forget"] >= 1
    rows = [json.loads(line) for line in (out / "probe.jsonl").read_text().splitlines()]
    assert {r["probe"] for r in rows} == {"lens"}
    assert module.main(["--out-root", str(tiny_run["out_root"] / "none"), "--models", "tiny"]) == 1


def test_lens_head_reads_the_gain_the_norm_really_applies():
    """Qwen3.5's RMSNorm multiplies by (1 + weight), Llama's by weight: the lens must follow the module."""

    class OnePlusNorm(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.weight, self.eps = torch.nn.Parameter(torch.randn(dim)), 1e-6

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * (1.0 + self.weight)

    class Fake:
        def __init__(self):
            self.model = SimpleNamespace(norm=OnePlusNorm(16))
            self._embed = torch.nn.Linear(16, 8, bias=False)

        def get_output_embeddings(self):
            return self._embed

    fake = Fake()
    x = torch.randn(5, 16)
    assert np.allclose(probe.lens_head(fake).to_final(x.numpy()), fake.model.norm(x).detach().numpy(), atol=1e-5)

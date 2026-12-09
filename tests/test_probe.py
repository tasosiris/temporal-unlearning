"""The logit lens on the tiny model."""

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
    assert summary["condition"] == "original" and summary["lens"]["n_forget"] >= 1
    rows = [json.loads(line) for line in (out / "probe.jsonl").read_text().splitlines()]
    assert {r["probe"] for r in rows} == {"lens"} and all(r["model"] == "tiny" for r in rows)
    stamp = (out / "probe_summary.json").stat().st_mtime_ns
    assert module.main(argv + ["--skip-existing"]) == 0
    assert (out / "probe_summary.json").stat().st_mtime_ns == stamp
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

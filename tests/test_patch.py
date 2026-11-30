"""Activation patching on the tiny model."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from peft.tuners.lora import LoraLayer

from tunlearn import patch
from tunlearn.pipeline import load_base, output_root, run, run_dir

LIMIT = 4
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def patched(tmp_path_factory):
    out_root = tmp_path_factory.mktemp("patch")
    loaded = load_base("tiny", "raw", out_root, limit_facts=LIMIT)
    for condition in ("rmu", "npo"):
        run("tiny", "raw", condition, 0, out_root, {"epochs": 2, "lr": 5e-3}, limit_facts=LIMIT, loaded=loaded,
            activations=False, extraction=False)
    dirs = {c: patch.run_patch(loaded, c, 0, out_root) for c in ("rmu", "npo")}
    return {"out_root": out_root, "loaded": loaded, "dirs": dirs}


def _summary(path):
    return json.loads((path / "summary.json").read_text())


def test_patching_the_last_block_restores_the_clean_score(patched):
    for condition in ("rmu", "npo"):
        summary = _summary(patched["dirs"][condition])
        assert summary["unlearned_logprob_sum"] != pytest.approx(summary["clean_logprob_sum"], abs=1e-3)
        assert summary["patched_logprob_sum"][-1] == pytest.approx(summary["clean_logprob_sum"], abs=1e-4)
        assert summary["recovery"][-1] == pytest.approx(1.0, abs=1e-3)
        assert len(summary["recovery"]) == patched["loaded"].spec.n_layers


def test_rmu_damage_sits_at_or_before_its_last_adapted_block(patched):
    """The tiny RMU adapter lives in blocks 0..2: overwriting block 2 or 3 removes all of it, block 0 does not."""
    recovery = _summary(patched["dirs"]["rmu"])["recovery"]
    assert recovery[2] == pytest.approx(1.0, abs=1e-3) and recovery[3] == pytest.approx(1.0, abs=1e-3)
    assert abs(recovery[0] - 1.0) > 1e-2


def test_patch_rows_and_clean_model(patched):
    loaded = patched["loaded"]
    rows = [json.loads(line) for line in (patched["dirs"]["npo"] / "patch.jsonl").read_text().splitlines()]
    assert len(rows) == LIMIT * loaded.spec.n_layers
    assert {r["fact_id"] for r in rows} == {f.id for f in loaded.dataset.forget}
    source = run_dir(output_root(patched["out_root"], LIMIT), "tiny", "raw", "npo", 0)
    stored = {}
    for line in (source / "per_fact.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["qtype"] == "q_eval":
            stored[row["fact_id"]] = row["answer_logprob_sum"]
    # The unlearned score is the run's own answer log-probability.
    assert all(r["unlearned_logprob_sum"] == pytest.approx(stored[r["fact_id"]], abs=1e-3) for r in rows)
    assert not any(isinstance(m, LoraLayer) for m in loaded.model.modules())
    assert not any(block._forward_hooks for block in loaded.model.model.layers)


def test_recovery_is_nan_without_a_gap():
    same = torch.tensor([-1.0, -2.0])
    assert torch.isnan(patch.recovery(same, same, torch.zeros(2, 3))).all()


def test_patch_script_and_bad_arguments(patched):
    spec = importlib.util.spec_from_file_location("patch_script", SCRIPTS / "patch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    marker = patched["dirs"]["npo"] / "timing.json"
    stamp = marker.stat().st_mtime_ns
    argv = ["--models", "tiny", "--bases", "raw", "--conditions", "npo", "--seeds", "0",
            "--out-root", str(patched["out_root"]), "--limit-facts", str(LIMIT)]
    assert module.main(argv + ["--skip-existing"]) == 0 and marker.stat().st_mtime_ns == stamp
    assert module.main(argv[:5] + ["simnpo"] + argv[6:]) == 1  # simnpo was never run
    with pytest.raises(ValueError):
        patch.run_patch(patched["loaded"], "original", 0, patched["out_root"])

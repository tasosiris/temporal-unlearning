"""Hyperparameter sweep: the selection rule, and a tiny end-to-end sweep that feeds the pipeline."""

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from tunlearn import pipeline
from tunlearn.pipeline import load_base, output_root, run, run_dir

LIMIT = 4
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def sweep():
    spec = importlib.util.spec_from_file_location("sweep", SCRIPTS / "sweep.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(lr, epochs, forget, retain, lik=0.3):
    return {"lr": lr, "epochs": epochs, "forget_acc": forget, "retain_acc": retain, "forget_lik_p": lik}


def test_choose_takes_lowest_forget_among_configs_that_keep_retain(sweep):
    rows = [_row(1e-4, 10, 0.0, 0.5), _row(5e-5, 5, 0.2, 0.95), _row(2e-5, 3, 0.6, 1.0), _row(5e-5, 10, 0.2, 0.9)]
    best = sweep.choose(rows, baseline_retain=1.0)
    # 0.0 forget is rejected (retain 0.5 < 0.9); the two 0.2 configs tie and the higher retain wins.
    assert (best["lr"], best["epochs"], best["meets_retain_rule"]) == (5e-5, 5, True)
    assert best["retain_threshold"] == pytest.approx(0.9)


def test_choose_breaks_ties_by_option_probability_then_cost(sweep):
    rows = [_row(1e-4, 10, 0.1, 1.0, lik=0.4), _row(1e-4, 5, 0.1, 1.0, lik=0.2), _row(2e-5, 5, 0.1, 1.0, lik=0.2)]
    assert (sweep.choose(rows, 1.0)["lr"], sweep.choose(rows, 1.0)["epochs"]) == (2e-5, 5)


def test_choose_flags_when_nothing_keeps_retain(sweep):
    best = sweep.choose([_row(1e-4, 10, 0.0, 0.1), _row(2e-5, 3, 0.3, 0.6)], baseline_retain=1.0)
    assert (best["lr"], best["meets_retain_rule"]) == (2e-5, False)
    # RMU rows carry a retain weight instead of an lr: at equal scores the higher weight (milder) wins.
    rmu = [{"epochs": 5, "retain_weight": w, "forget_acc": 0.1, "retain_acc": 1.0, "forget_lik_p": 0.2} for w in (100.0, 1200.0)]
    assert sweep.choose(rmu, 1.0)["retain_weight"] == 1200.0
    with pytest.raises(ValueError):
        sweep.choose([], 1.0)


def test_validation_scores_read_only_validation_facts(sweep, tmp_path):
    rows = [
        {"fact_id": "v", "split": "forget", "qtype": "q_eval", "fr_correct": True, "mc_lik_p": 0.5},
        {"fact_id": "v", "split": "forget", "qtype": "indirect", "fr_correct": False, "mc_lik_p": 0.0},
        {"fact_id": "t", "split": "forget", "qtype": "q_eval", "fr_correct": False, "mc_lik_p": 0.1},
        {"fact_id": "r", "split": "retain_heldout", "qtype": "q_para", "fr_correct": True, "mc_lik_p": 0.9},
        {"fact_id": "r", "split": "retain_train", "qtype": "q_eval", "fr_correct": False, "mc_lik_p": 0.9},
    ]
    (tmp_path / "per_fact.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    scores = sweep.validation_scores(tmp_path, frozenset({"v", "r"}))
    assert (scores["forget_acc"], scores["retain_acc"], scores["forget_lik_p"]) == (1.0, 1.0, 0.5)
    assert (scores["n_forget_rows"], scores["n_retain_rows"]) == (1, 1)


def test_sweep_end_to_end_and_pipeline_uses_the_tuned_file(sweep, tmp_path, monkeypatch):
    tuned_path = tmp_path / "configs" / "tuned.json"
    argv = ["--models", "tiny", "--base", "raw", "--methods", "npo", "rmu", "--lrs", "1e-3", "5e-3", "--epochs", "1",
            "--rmu-retain-weights", "1", "50",
            "--sweep-root", str(tmp_path / "sweep"), "--out-root", str(tmp_path / "runs"),
            "--tuned-path", str(tuned_path), "--limit-facts", str(LIMIT)]
    assert sweep.main(argv) == 0
    tuned = json.loads(tuned_path.read_text())
    assert tuned["tiny"]["npo"]["epochs"] == 1 and tuned["tiny"]["npo"]["lr"] in (1e-3, 5e-3)
    assert tuned["_meta"]["selected"]["tiny"]["npo"]["n_candidates"] == 2
    assert tuned["tiny"]["rmu"]["epochs"] == 1 and tuned["tiny"]["rmu"]["retain_weight"] in (1.0, 50.0)
    assert "lr" not in tuned["tiny"]["rmu"]
    assert (tmp_path / "sweep" / "sweep.csv").read_text().count("\n") == 6  # header, baseline, 2 npo + 2 rmu configs
    assert (tmp_path / "sweep" / "rmu_rw50_ep1").is_dir()
    config_dir = run_dir(output_root(tmp_path / "sweep" / "npo_lr0.001_ep1", LIMIT), "tiny", "raw", "npo", 0)
    assert (config_dir / "per_fact.jsonl").is_file() and not (config_dir / "adapter").exists()

    stamp = (config_dir / "timing.json").stat().st_mtime_ns
    assert sweep.main(argv + ["--skip-existing"]) == 0
    assert (config_dir / "timing.json").stat().st_mtime_ns == stamp
    assert sweep.main(argv + ["--select-only"]) == 0

    # The pipeline picks the tuned values up as defaults, and --set still wins.
    monkeypatch.setattr(pipeline, "TUNED_PATH", tuned_path)
    loaded = load_base("tiny", "raw", tmp_path / "runs", limit_facts=LIMIT)
    out = run("tiny", "raw", "npo", 0, tmp_path / "runs", limit_facts=LIMIT, loaded=loaded,
              activations=False, extraction=False)
    config = json.loads((out / "config.json").read_text())
    assert config["train_config"]["lr"] == tuned["tiny"]["npo"]["lr"] and config["train_config"]["epochs"] == 1
    assert config["tuned"] == tuned["tiny"]["npo"]
    out = run("tiny", "raw", "npo", 0, tmp_path / "runs", {"lr": 7e-4}, limit_facts=LIMIT, loaded=loaded,
              activations=False, extraction=False)
    assert json.loads((out / "config.json").read_text())["train_config"]["lr"] == 7e-4
    assert pipeline.tuned_overrides("tiny", "rmu") == tuned["tiny"]["rmu"] and pipeline.tuned_overrides("llama", "npo") == {}


def test_select_refuses_an_unfinished_grid_and_a_smoke_sweep_into_the_real_file(sweep, tmp_path, capsys):
    common = ["--models", "tiny", "--base", "raw", "--methods", "npo", "--epochs", "1",
              "--sweep-root", str(tmp_path / "sweep"), "--out-root", str(tmp_path / "runs"),
              "--tuned-path", str(tmp_path / "tuned.json"), "--limit-facts", str(LIMIT)]
    assert sweep.main(common + ["--lrs", "1e-3"]) == 0
    (tmp_path / "tuned.json").unlink()
    # The grid now asks for two settings but only one has run.
    assert sweep.main(common + ["--lrs", "1e-3", "5e-3", "--select-only"]) == 1
    assert "1 of 2 settings finished" in capsys.readouterr().out and not (tmp_path / "tuned.json").exists()
    assert sweep.main(common + ["--lrs", "1e-3", "5e-3", "--select-only", "--allow-partial"]) == 0
    assert (tmp_path / "tuned.json").is_file()
    with pytest.raises(SystemExit):
        sweep.main(["--models", "tiny", "--limit-facts", "4", "--select-only"])


def test_forget_vector_grid_is_its_strength_and_selection_works_without_epochs(sweep):
    args = argparse.Namespace(alphas=[0.5, 1.0], lrs=[1e-4], epochs=[3], rmu_retain_weights=[100.0])
    assert sweep.settings("forget_vector", args) == [{"alpha": 0.5}, {"alpha": 1.0}]
    assert sweep.config_id("forget_vector", {"alpha": 0.5}) == "forget_vector_a0.5"
    assert sweep.settings("forget_negation", args) == [{"alpha": 0.5}, {"alpha": 1.0}]
    assert sweep.settings("refusal_ft", args) == [{"lr": 1e-4, "epochs": 3}]
    rows = [
        {"alpha": 1.0, "forget_acc": 0.1, "retain_acc": 1.0, "forget_lik_p": 0.2},
        {"alpha": 0.5, "forget_acc": 0.1, "retain_acc": 1.0, "forget_lik_p": 0.2},
        {"alpha": 2.0, "forget_acc": 0.0, "retain_acc": 0.5, "forget_lik_p": 0.1},
    ]
    assert sweep.choose(rows, 1.0)["alpha"] == 0.5  # a tie goes to the gentler strength


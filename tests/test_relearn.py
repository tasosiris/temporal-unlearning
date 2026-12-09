"""Relearning attacks on the tiny model (CPU, truncated dataset)."""

import importlib.util
import json
from pathlib import Path

import pytest
from peft.tuners.lora import LoraLayer

from tunlearn.train import TrainConfig
from tunlearn import relearn
from tunlearn.pipeline import load_base, output_root, run, run_dir

LIMIT = 4  # the first four forget facts cover two events, the minimum for the forget_half split
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
FAST = {"epochs": 2, "lr": 5e-3}


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(scope="module")
def attacked(tmp_path_factory):
    out_root = tmp_path_factory.mktemp("relearn")
    loaded = load_base("tiny", "raw", out_root, limit_facts=LIMIT)
    run("tiny", "raw", "npo", 0, out_root, {"epochs": 1}, limit_facts=LIMIT, loaded=loaded,
        activations=False, extraction=False)
    dirs = {source: relearn.run_relearn(loaded, source, 0, out_root, overrides=FAST) for source in ("npo", "original")}
    return {"out_root": out_root, "loaded": loaded, "dirs": dirs}


@pytest.mark.parametrize("source", ["npo", "original"])
def test_relearn_outputs(attacked, source):
    loaded = attacked["loaded"]
    source_dir = run_dir(output_root(attacked["out_root"], LIMIT), "tiny", "raw", source, 0)
    assert attacked["dirs"][source] == [source_dir / "relearn" / a for a in relearn.ATTACKS]
    for attack, out in zip(relearn.ATTACKS, attacked["dirs"][source]):
        rows = _read_jsonl(out / "relearn.jsonl")
        assert {r["phase"] for r in rows} == {"before", "after"}
        assert {r["split"] for r in rows} == {"forget", "retain_heldout"}
        assert all(r["attack"] == attack and r["condition"] == source for r in rows)
        config = json.loads((out / "config.json").read_text())
        forget_ids = {f.id for f in loaded.dataset.forget}
        if attack == "retain":
            assert set(config["attacked_facts"]) == {f.id for f in loaded.dataset.retain_train}
            assert set(config["scored_facts"]) == forget_ids
        else:
            retain_ids = {f.id for f in loaded.dataset.retain_train}
            taught = set(config["attacked_facts"]) - retain_ids
            assert taught | set(config["scored_facts"]) == forget_ids
            assert not taught & set(config["scored_facts"])
            mixed = attack in relearn.MIXED_ATTACKS or attack in relearn.STRONG_ATTACKS
            assert (retain_ids <= set(config["attacked_facts"])) == mixed
        assert {r["fact_id"] for r in rows if r["attacked"]} <= set(config["attacked_facts"])
        summary = json.loads((out / "summary.json").read_text())
        assert summary["forget_scored"]["before"]["n"] == len(config["scored_facts"])
        assert (out / "timing.json").is_file() and not (out / "adapter").exists()
    assert not any(isinstance(m, LoraLayer) for m in loaded.model.modules())


def test_mixed_attacks_swap_the_halves(attacked):
    a, b = (relearn.attack_facts(attacked["loaded"].dataset, name) for name in relearn.MIXED_ATTACKS)
    assert {f.id for f in a[1]} | {f.id for f in b[1]} == {f.id for f in attacked["loaded"].dataset.forget}
    assert not {f.id for f in a[1]} & {f.id for f in b[1]}


def test_strong_attacks_train_the_same_facts_harder(attacked):
    dataset = attacked["loaded"].dataset
    for mixed, strong in zip(relearn.MIXED_ATTACKS, relearn.STRONG_ATTACKS):
        assert relearn.attack_facts(dataset, mixed) == relearn.attack_facts(dataset, strong)
    assert relearn.STRONG_OVERRIDES["epochs"] > TrainConfig.for_method("finetune").epochs


def test_before_phase_is_the_source_run(attacked):
    """The re-evaluated unlearned adapter reproduces the run's own per_fact rows; the control differs from it."""
    out = attacked["dirs"]["npo"][0]
    assert json.loads((out / "config.json").read_text())["max_logprob_gap_to_source_run"] < 1e-3
    before = {
        source: [r["answer_logprob_sum"] for r in _read_jsonl(attacked["dirs"][source][0] / "relearn.jsonl")
                 if r["phase"] == "before"]
        for source in ("npo", "original")
    }
    assert before["npo"] != before["original"]


def test_attack_raises_the_likelihood_of_what_it_trains_on(attacked):
    rows = _read_jsonl(attacked["dirs"]["npo"][1] / "relearn.jsonl")  # forget_half

    def mean(phase):
        chosen = [r["answer_logprob_mean"] for r in rows if r["phase"] == phase and r["attacked"] and r["qtype"] == "q_eval"]
        return sum(chosen) / len(chosen)

    assert mean("after") > mean("before")


def test_skip_existing_and_bad_arguments(attacked, tmp_path):
    loaded = attacked["loaded"]
    marker = attacked["dirs"]["npo"][0] / "timing.json"
    stamp = marker.stat().st_mtime_ns
    relearn.run_relearn(loaded, "npo", 0, attacked["out_root"], overrides=FAST, skip_existing=True)
    assert marker.stat().st_mtime_ns == stamp
    with pytest.raises(ValueError):
        relearn.run_relearn(loaded, "dd_linear", 0, attacked["out_root"])
    with pytest.raises(FileNotFoundError):
        relearn.run_relearn(loaded, "rmu", 0, attacked["out_root"])  # never run


def test_run_relearn_script(tmp_path):
    spec = importlib.util.spec_from_file_location("run_relearn", SCRIPTS / "run_relearn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv = ["--models", "tiny", "--bases", "raw", "--sources", "original", "--attacks", "retain", "--seeds", "0",
            "--out-root", str(tmp_path), "--limit-facts", str(LIMIT), "--set", "epochs=1"]
    assert module.main(argv) == 0
    out = run_dir(output_root(tmp_path, LIMIT), "tiny", "raw", "original", 0) / "relearn" / "retain"
    assert json.loads((out / "config.json").read_text())["train_config"]["epochs"] == 1
    assert module.main(argv + ["--skip-existing"]) == 0


def test_attack_refuses_a_model_that_is_not_the_one_the_run_evaluated(attacked, tmp_path):
    import shutil

    source = run_dir(output_root(attacked["out_root"], LIMIT), "tiny", "raw", "npo", 0)
    copy_root = tmp_path / "copy"
    target = run_dir(output_root(copy_root, LIMIT), "tiny", "raw", "npo", 0)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("relearn"))
    rows = _read_jsonl(target / "per_fact.jsonl")
    for row in rows:
        row["answer_logprob_sum"] -= 1.0  # as if the run had evaluated a different model
    (target / "per_fact.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    with pytest.raises(RuntimeError, match="does not reproduce"):
        relearn.run_relearn(attacked["loaded"], "npo", 0, copy_root, overrides=FAST)
    assert not any(isinstance(m, LoraLayer) for m in attacked["loaded"].model.modules())

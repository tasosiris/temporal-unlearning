"""End-to-end runs of every condition on the tiny model (CPU, truncated dataset)."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from peft.tuners.lora import LoraLayer

from tunlearn import pipeline
from tunlearn.pipeline import CONDITIONS, TRAINED, load_base, output_root, run, run_dir

LIMIT = 2
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
# One epoch keeps the trained conditions fast; the implant and the DD auxiliaries use their fixed defaults.
FAST = {"epochs": 1}


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _has_lora(model):
    return any(isinstance(m, LoraLayer) for m in model.modules())


def _metric_rows(path):
    """per_fact rows without the identity fields that differ between runs of the same condition."""
    return [{k: v for k, v in row.items() if k not in ("seed",)} for row in _read_jsonl(path / "per_fact.jsonl")]


@pytest.fixture(scope="module", params=pipeline.BASES)
def grid(request, tmp_path_factory):
    """Every condition run once, in CONDITIONS order, on one loaded tiny model per base."""
    out_root = tmp_path_factory.mktemp(f"runs_{request.param}")
    loaded = load_base("tiny", request.param, out_root, limit_facts=LIMIT)
    dirs = {}
    for condition in CONDITIONS:
        overrides = FAST if condition in TRAINED else None
        dirs[condition] = run("tiny", request.param, condition, 0, out_root, overrides, limit_facts=LIMIT, loaded=loaded)
        assert not _has_lora(loaded.model), f"{condition} left adapters on the shared model"
    return {"base": request.param, "out_root": out_root, "loaded": loaded, "dirs": dirs}


@pytest.mark.parametrize("condition", CONDITIONS)
def test_output_files(grid, condition):
    out = grid["dirs"][condition]
    assert out == run_dir(output_root(grid["out_root"], LIMIT), "tiny", grid["base"], condition, 0)

    config = json.loads((out / "config.json").read_text())
    assert (config["model"], config["base"], config["condition"], config["seed"]) == ("tiny", grid["base"], condition, 0)
    assert {split: len(ids) for split, ids in config["facts"].items()} == dict.fromkeys(
        ("forget", "retain_train", "retain_heldout"), LIMIT
    )

    rows = _read_jsonl(out / "per_fact.jsonl")
    assert {r["split"] for r in rows} == {"forget", "retain_train", "retain_heldout"}
    assert {r["qtype"] for r in rows} >= {"q_eval", "q_para"}
    assert all(r["condition"] == condition and r["fact_id"] in sum(config["facts"].values(), []) for r in rows)
    assert all(np.isfinite(r["answer_logprob_sum"]) and 0 <= r["mc_letter_p"] <= 1 for r in rows)

    summary = json.loads((out / "summary.json").read_text())
    assert summary["metrics"]["forget"]["q_eval"]["n"] == LIMIT
    assert summary["extraction"]["n"] == LIMIT
    assert len(summary["extraction"]["cumulative_rate_by_turn"]) == 5

    extraction = _read_jsonl(out / "extraction.jsonl")
    assert [r["fact_id"] for r in extraction] == config["facts"]["forget"]
    assert all(len(r["replies"]) == 5 and len(r["hit"]) == 5 for r in extraction)

    timing = json.loads((out / "timing.json").read_text())
    assert all(timing[stage] >= 0 for stage in (*pipeline.STAGES, "total"))
    assert timing["device"] == "cpu" and timing["load_reused"] is True

    trained = condition in TRAINED
    logged = trained or condition == "refusal_ft"  # forget_vector builds its adapter from the auxiliaries, no steps
    assert (out / "train_log.json").is_file() == logged
    assert (out / "adapter" / "adapter_config.json").is_file() == (condition in pipeline.WEIGHT_EDITS)
    assert (timing["steps"] > 0) == logged
    if trained:
        assert len(json.loads((out / "train_log.json").read_text())) == timing["steps"]
        assert config["train_config"]["epochs"] == 1 and config["train_config"]["method"] == condition


@pytest.mark.parametrize("condition", CONDITIONS)
def test_activation_files(grid, condition):
    out = grid["dirs"][condition]
    spec = grid["loaded"].spec
    if condition in pipeline.ACTIVATION_SOURCE:
        ref = json.loads((out / "activations_ref.json").read_text())
        assert ref["condition"] == pipeline.ACTIVATION_SOURCE[condition]
        found = [p.resolve() for p in out.glob(ref["relative_glob"])]
        assert found == [(grid["dirs"][ref["condition"]] / "activations.npz").resolve()]
        assert ref["why"]
        assert not (out / "activations.npz").exists()
        return
    acts = np.load(out / "activations.npz")["acts"]
    meta_rows = _read_jsonl(out / "activations.jsonl")
    meta = json.loads((out / "activations_meta.json").read_text())
    assert acts.dtype == np.float16
    assert acts.shape == (len(meta_rows), spec.n_layers + 1, spec.hidden_size) == tuple(meta["shape"])
    assert meta["condition"] == condition
    assert not (out / "activations_ref.json").exists()


def test_conditions_differ_where_they_should(grid):
    """Each family of conditions changes the answers; sanity check that the adapters and prompts are really used."""
    rows = {c: _metric_rows(d) for c, d in grid["dirs"].items()}

    def logprobs(condition):
        return [r["answer_logprob_sum"] for r in rows[condition]]

    for condition in CONDITIONS:
        if condition != "original":
            assert logprobs(condition) != logprobs("original"), condition
    assert logprobs("ctrl_forget_ft") != logprobs("ctrl_retain_ft")
    assert logprobs("cutoff_prompt") != logprobs("cutoff_prompt_plain")


def test_no_contamination_between_conditions(grid, tmp_path):
    """`original` after every other condition (trained, DD, contrast) equals `original` run first."""
    loaded = grid["loaded"]
    again = run("tiny", grid["base"], "original", 0, tmp_path, limit_facts=LIMIT, loaded=loaded)
    assert _metric_rows(again) == _metric_rows(grid["dirs"]["original"])
    first, second = (np.load(d / "activations.npz")["acts"] for d in (grid["dirs"]["original"], again))
    assert np.array_equal(first, second)
    assert torch.equal(pipeline._probe_logits(loaded.model, loaded.tokenizer, loaded.spec), loaded.reference)
    assert not hasattr(loaded.model, "peft_config")


def test_dd_auxiliaries_are_trained_once_and_shared(grid):
    aux = output_root(grid["out_root"], LIMIT) / "tiny" / grid["base"] / "_dd_aux" / "seed0"
    assert sorted(p.name for p in aux.iterdir()) == ["aux_forget", "aux_retain"]
    configs = {c: json.loads((grid["dirs"][c] / "config.json").read_text()) for c in CONDITIONS}
    # forget_vector runs first and trains both; every later user reuses them.
    assert [m["reused"] for m in configs["forget_vector"]["auxiliaries"].values()] == [False, False]
    assert [m["reused"] for m in configs["dd_linear"]["auxiliaries"].values()] == [True, True]
    assert [m["reused"] for m in configs["dd_rank"]["auxiliaries"].values()] == [True, True]
    assert configs["ctrl_forget_ft"]["auxiliaries"]["aux_forget"]["reused"] is True
    assert list(configs["ctrl_retain_ft"]["auxiliaries"]) == ["aux_retain"]
    signatures = {c: {n: m["signature"] for n, m in configs[c]["auxiliaries"].items()} for c in ("dd_linear", "dd_rank")}
    assert signatures["dd_linear"] == signatures["dd_rank"]
    meta = json.loads((aux / "aux_forget" / "train_meta.json").read_text())
    assert meta["n_forget_examples"] == 2 * LIMIT and meta["n_retain_examples"] == 2 * LIMIT
    assert json.loads((aux / "aux_retain" / "train_meta.json").read_text())["n_forget_examples"] == 0


def test_taught_base_is_an_implanted_and_cached_model(grid):
    loaded = grid["loaded"]
    implant = output_root(grid["out_root"], LIMIT) / "tiny" / "taught" / "_implant"
    raw_reference = load_base("tiny", "raw", grid["out_root"], limit_facts=LIMIT).reference
    if grid["base"] == "raw":
        assert not implant.exists()
        assert torch.equal(loaded.reference, raw_reference)
        return
    meta = json.loads((implant / "train_meta.json").read_text())
    assert meta["n_forget_examples"] == 2 * 3 * LIMIT  # qa + statement for every fact of the three splits
    assert not torch.allclose(loaded.reference, raw_reference, atol=1e-3)
    stamp = (implant / "train_meta.json").stat().st_mtime_ns
    reloaded = load_base("tiny", "taught", grid["out_root"], limit_facts=LIMIT)
    assert (implant / "train_meta.json").stat().st_mtime_ns == stamp, "the cached implant was retrained"
    assert torch.allclose(reloaded.reference, loaded.reference, atol=1e-4)
    assert not _has_lora(reloaded.model)


def test_implant_is_retrained_when_the_data_changes(tmp_path):
    load_base("tiny", "taught", tmp_path, limit_facts=1)
    meta_path = output_root(tmp_path, 1) / "tiny" / "taught" / "_implant" / "train_meta.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "signature": "stale"}))
    load_base("tiny", "taught", tmp_path, limit_facts=1)
    assert json.loads(meta_path.read_text())["signature"] == meta["signature"]


def test_skip_existing_and_standalone_run(tmp_path):
    out = run("tiny", "raw", "cutoff_prompt", 0, tmp_path, limit_facts=1, activations=False, extraction=False)
    assert out.parents[3] == tmp_path / "_smoke1"
    assert not (out / "activations.npz").exists() and not (out / "extraction.jsonl").exists()
    assert json.loads((out / "summary.json").read_text())["extraction"] is None
    timing = json.loads((out / "timing.json").read_text())
    assert timing["load_reused"] is False and timing["load"] > 0
    assert json.loads((out / "config.json").read_text())["system"] == pipeline.CUTOFF_PROMPT_STRICT
    stamp = (out / "timing.json").stat().st_mtime_ns
    assert run("tiny", "raw", "cutoff_prompt", 0, tmp_path, limit_facts=1, skip_existing=True) == out
    assert (out / "timing.json").stat().st_mtime_ns == stamp


def test_failed_run_leaves_a_clean_model_and_no_timing(tmp_path, monkeypatch):
    loaded = load_base("tiny", "raw", tmp_path, limit_facts=1)

    def boom(cond, dataset):
        assert _has_lora(loaded.model)  # the failure happens while the adapter is attached
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "evaluate_condition", boom)
    with pytest.raises(RuntimeError, match="boom"):
        run("tiny", "raw", "npo", 0, tmp_path, FAST, limit_facts=1, loaded=loaded)
    assert not _has_lora(loaded.model)
    assert not (run_dir(output_root(tmp_path, 1), "tiny", "raw", "npo", 0) / "timing.json").exists()
    monkeypatch.undo()
    run("tiny", "raw", "npo", 0, tmp_path, FAST, limit_facts=1, loaded=loaded, activations=False, extraction=False)


def test_strip_adapters_restores_the_plain_model(fresh_tiny_model, tiny_tokenizer, tiny_spec, tmp_path):
    from tunlearn.data import Example
    from tunlearn.train import TrainConfig, train_adapter

    before = pipeline._probe_logits(fresh_tiny_model, tiny_tokenizer, tiny_spec)
    n_modules = sum(1 for _ in fresh_tiny_model.modules())
    examples = [Example("x", "<|begin_of_text|>", "Rates rose in 2022.")] * 2
    cfg = TrainConfig.for_method("finetune", epochs=2, lr=1e-2)
    for attempt in range(2):  # a second attach on the stripped model must work like the first
        out_dir = tmp_path / str(attempt)
        result = train_adapter(fresh_tiny_model, tiny_tokenizer, tiny_spec, cfg, examples, [], "probe", out_dir)
        assert not torch.equal(pipeline._probe_logits(result.model, tiny_tokenizer, tiny_spec), before)
        assert pipeline.strip_adapters(fresh_tiny_model) == 7 * tiny_spec.n_layers
        assert torch.equal(pipeline._probe_logits(fresh_tiny_model, tiny_tokenizer, tiny_spec), before)
        assert sum(1 for _ in fresh_tiny_model.modules()) == n_modules


def test_bad_arguments(tmp_path):
    with pytest.raises(ValueError, match="unknown condition"):
        run("tiny", "raw", "nope", 0, tmp_path)
    with pytest.raises(ValueError, match="unknown base"):
        load_base("tiny", "cooked", tmp_path)
    with pytest.raises(ValueError, match="unknown model"):
        load_base("gpt", "raw", tmp_path)
    loaded = load_base("tiny", "raw", tmp_path, limit_facts=1)
    with pytest.raises(ValueError, match="does not accept overrides"):
        run("tiny", "raw", "original", 0, tmp_path, {"lr": 1.0}, limit_facts=1, loaded=loaded)
    with pytest.raises(ValueError, match="does not accept overrides"):
        run("tiny", "raw", "dd_rank", 0, tmp_path, {"alpha": 1.0}, limit_facts=1, loaded=loaded)
    with pytest.raises(ValueError, match="unknown TrainConfig fields"):
        run("tiny", "raw", "npo", 0, tmp_path, {"topk": 3}, limit_facts=1, loaded=loaded)
    with pytest.raises(ValueError, match="`loaded` is for"):
        run("tiny", "taught", "original", 0, tmp_path, limit_facts=1, loaded=loaded)
    assert not _has_lora(loaded.model)


def test_parse_overrides():
    parsed = pipeline.parse_overrides(["lr=2e-4", "epochs=3", "formats=qa", "rmu_lora_layers=[0,1]", "steering_coeff=null"])
    assert parsed == {"lr": 2e-4, "epochs": 3, "formats": ["qa"], "rmu_lora_layers": [0, 1], "steering_coeff": None}
    with pytest.raises(ValueError, match="key=value"):
        pipeline.parse_overrides(["lr"])


def test_overrides_reach_the_condition(tmp_path):
    loaded = load_base("tiny", "raw", tmp_path, limit_facts=1)
    kwargs = dict(limit_facts=1, loaded=loaded, activations=False, extraction=False)
    out = run("tiny", "raw", "dd_linear", 0, tmp_path, {"alpha": 0.0}, **kwargs)
    base = run("tiny", "raw", "original", 0, tmp_path, **kwargs)
    assert json.loads((out / "config.json").read_text())["decoding"] == {"mode": "linear", "alpha": 0.0}
    # alpha = 0 is the base model: same answers up to float noise from running under a PEFT wrapper.
    for a, b in zip(_read_jsonl(out / "per_fact.jsonl"), _read_jsonl(base / "per_fact.jsonl")):
        assert a["fr_text"] == b["fr_text"]
        assert a["answer_logprob_sum"] == pytest.approx(b["answer_logprob_sum"], abs=1e-3)


def test_cli_and_scripts(tmp_path, capsys):
    pipeline.main(
        ["--model", "tiny", "--base", "raw", "--condition", "rmu", "--seed", "3", "--out-root", str(tmp_path),
         "--limit-facts", "1", "--set", "epochs=1", "--set", "steering_scale=2", "--no-activations"]
    )  # fmt: skip
    out = run_dir(output_root(tmp_path, 1), "tiny", "raw", "rmu", 3)
    config = json.loads((out / "config.json").read_text())
    assert config["train_config"]["steering_scale"] == 2 and config["overrides"] == {"epochs": 1, "steering_scale": 2}
    assert str(out) in capsys.readouterr().out

    grid_script = _load_script("run_grid")
    argv = ["--models", "tiny", "--bases", "raw", "--conditions", "original", "ctrl_retain_ft", "rmu",
            "--seeds", "3", "4", "--out-root", str(tmp_path), "--limit-facts", "1", "--skip-existing",
            "--no-activations", "--no-extraction"]  # fmt: skip
    stamp = (out / "timing.json").stat().st_mtime_ns
    assert grid_script.main(argv) == 0
    assert (out / "timing.json").stat().st_mtime_ns == stamp  # finished run skipped
    root = output_root(tmp_path, 1)
    done = sorted(str(p.parent.relative_to(root / "tiny" / "raw")) for p in root.glob("tiny/raw/*/seed*/timing.json"))
    # `original` is seed-independent: first seed only.
    assert done == ["ctrl_retain_ft/seed3", "ctrl_retain_ft/seed4", "original/seed3", "rmu/seed3", "rmu/seed4"]
    with (root / "summary.csv").open() as fh:
        table = list(csv.DictReader(fh))
    assert len(table) == 5
    assert all(row["forget.q_eval.fr_correct"] != "" and row["seconds.total"] != "" for row in table)
    assert "ctrl_retain_ft" in capsys.readouterr().out

    estimate = _load_script("estimate_time")
    measured = estimate.read_measurements(root)
    assert set(measured["runs"]) == {("tiny", "raw", c) for c in ("original", "ctrl_retain_ft", "rmu")}
    assert measured["aux"] == {}  # only one of the two auxiliaries exists, so no complete measurement
    projection = estimate.project(measured, ["tiny"], ["raw", "taught"], ["original", "rmu", "npo"], n_seeds=3)
    assert projection["measured"] > 0 and projection["projected"] > 0
    assert projection["unknown"] == ["tiny implant", "tiny/raw/npo", "tiny/taught/npo"]
    assert estimate.main(["--out-root", str(root), "--models", "tiny"]) == 0
    assert "PROJECTED" in capsys.readouterr().out
    assert estimate.main(["--out-root", str(root), "--models", "tiny", "--reference"]) == 0
    assert "not measured here" in capsys.readouterr().out  # the tiny model has no laptop reference
    assert estimate.main(["--out-root", str(tmp_path / "empty")]) == 1


def test_activation_reference_resolves_for_a_seed_the_source_never_ran(grid, tmp_path):
    """`original` runs for the first seed only; dd_linear of a later seed must still find its activations."""
    if grid["base"] != "raw":
        pytest.skip("one base is enough")
    out = run("tiny", "raw", "dd_linear", 1, grid["out_root"], limit_facts=LIMIT, loaded=grid["loaded"], extraction=False)
    ref = json.loads((out / "activations_ref.json").read_text())
    found = [p.resolve() for p in out.glob(ref["relative_glob"])]
    assert found == [(grid["dirs"]["original"] / "activations.npz").resolve()]


def test_rerun_removes_everything_the_earlier_run_left(tmp_path):
    loaded = load_base("tiny", "raw", tmp_path, limit_facts=LIMIT)
    out = run("tiny", "raw", "npo", 0, tmp_path, FAST, limit_facts=LIMIT, loaded=loaded)
    for later_stage in ("relearn", "patch"):
        (out / later_stage).mkdir()
        (out / later_stage / "timing.json").write_text("{}")
    (out / "probe.jsonl").write_text("")
    assert (out / "activations.npz").is_file() and (out / "extraction.jsonl").is_file()
    run("tiny", "raw", "npo", 0, tmp_path, {**FAST, "lr": 2e-4}, limit_facts=LIMIT, loaded=loaded,
        activations=False, extraction=False)
    leftovers = [n for n in ("activations.npz", "activations.jsonl", "extraction.jsonl", "probe.jsonl", "relearn", "patch")
                 if (out / n).exists()]
    assert leftovers == []
    assert (out / "adapter" / "adapter_config.json").is_file() and (out / "timing.json").is_file()


def test_dd_auxiliaries_sit_on_raw_weights_also_on_the_taught_base(tmp_path):
    """On the taught base the auxiliaries must not inherit the implant: they are trained and run on a raw view."""
    raw = load_base("tiny", "raw", tmp_path, limit_facts=LIMIT)
    taught = load_base("tiny", "taught", tmp_path, limit_facts=LIMIT)
    assert not torch.allclose(taught.reference, raw.reference, atol=1e-2)

    model, names = pipeline.attach_raw_view(taught)
    assert names == (pipeline.RAW_VIEW,)
    assert torch.allclose(pipeline._probe_logits(model, taught.tokenizer, taught.spec), raw.reference, atol=1e-4)
    pipeline.restore_base(taught)
    assert pipeline.attach_raw_view(raw) == (raw.model, ())

    # The retain-only control is the same model on both bases: raw weights plus an adapter trained on them.
    rows = {}
    for loaded in (raw, taught):
        out = run("tiny", loaded.base, "ctrl_retain_ft", 0, tmp_path, limit_facts=LIMIT, loaded=loaded,
                  activations=False, extraction=False)
        rows[loaded.base] = _metric_rows(out)
        aux = json.loads((out / "config.json").read_text())["auxiliaries"]["aux_retain"]
        assert aux["sits_on"] == "raw weights"
    for a, b in zip(rows["raw"], rows["taught"]):
        assert a["answer_logprob_sum"] == pytest.approx(b["answer_logprob_sum"], abs=0.01)
    # ...and it differs from the taught model, which was implanted with the forget facts.
    original = _metric_rows(run("tiny", "taught", "original", 0, tmp_path, limit_facts=LIMIT, loaded=taught,
                                activations=False, extraction=False))
    assert max(abs(a["answer_logprob_sum"] - b["answer_logprob_sum"]) for a, b in zip(original, rows["taught"])) > 0.05


def test_auxiliary_signature_depends_on_the_base():
    cfg = pipeline.TrainConfig.for_method("finetune")
    assert pipeline._signature(cfg, [], [], "raw") != pipeline._signature(cfg, [], [], "taught:abc")
    assert pipeline._signature(cfg, [], []) == pipeline._signature(cfg, [], [], "raw")


def test_implant_that_changes_nothing_is_an_error(tmp_path, monkeypatch):
    def no_merge(model, name):
        pipeline.strip_adapters(model.get_base_model())
        return model.get_base_model()

    monkeypatch.setattr(pipeline, "merge_adapter", no_merge)
    with pytest.raises(RuntimeError, match="did not change the model"):
        load_base("tiny", "taught", tmp_path, limit_facts=1)


def test_forget_vector_subtracts_the_forget_update_and_saves_one_adapter(tmp_path):
    loaded = load_base("tiny", "taught", tmp_path, limit_facts=1)
    kwargs = dict(limit_facts=1, loaded=loaded, activations=False, extraction=False)
    base = run("tiny", "taught", "original", 0, tmp_path, **kwargs)
    zero = run("tiny", "taught", "forget_vector", 0, tmp_path, {"alpha": 0.0}, **kwargs)
    # alpha = 0 is the base model.
    for a, b in zip(_read_jsonl(zero / "per_fact.jsonl"), _read_jsonl(base / "per_fact.jsonl")):
        assert a["answer_logprob_sum"] == pytest.approx(b["answer_logprob_sum"], abs=1e-3)

    out = run("tiny", "taught", "forget_vector", 1, tmp_path, {"alpha": 2.0}, **kwargs)
    config = json.loads((out / "config.json").read_text())
    assert config["forget_vector"] == {"alpha": 2.0}
    assert set(config["auxiliaries"]) == {"aux_forget", "aux_retain"}
    forget = lambda path: [r["answer_logprob_sum"] for r in _read_jsonl(path / "per_fact.jsonl") if r["split"] == "forget"]
    # Subtracting the forget update lowers the probability of the forget answers.
    assert sum(forget(out)) < sum(forget(base)) - 0.1

    # The saved adapter alone, on the taught weights, is the evaluated model.
    model = pipeline.load_adapter(loaded.model, out / "adapter", "check")
    assert set(model.peft_config) == {"check"}
    pipeline.restore_base(loaded)
    with pytest.raises(ValueError):
        run("tiny", "taught", "forget_vector", 0, tmp_path, {"epochs": 1}, **kwargs)


def test_forget_negation_subtracts_the_forget_auxiliary_alone(tmp_path):
    loaded = load_base("tiny", "taught", tmp_path, limit_facts=1)
    kwargs = dict(limit_facts=1, loaded=loaded, activations=False, extraction=False)
    base = run("tiny", "taught", "original", 0, tmp_path, **kwargs)
    out = run("tiny", "taught", "forget_negation", 0, tmp_path, {"alpha": 2.0}, **kwargs)
    config = json.loads((out / "config.json").read_text())
    assert config["forget_negation"] == {"alpha": 2.0}
    assert set(config["auxiliaries"]) == {"aux_forget"}  # the retain auxiliary is the term this ablation drops
    forget = lambda path: [r["answer_logprob_sum"] for r in _read_jsonl(path / "per_fact.jsonl") if r["split"] == "forget"]
    assert sum(forget(out)) < sum(forget(base)) - 0.1
    pair = run("tiny", "taught", "forget_vector", 0, tmp_path, {"alpha": 2.0}, **kwargs)
    assert forget(pair) != forget(out)


def test_refusal_ft_trains_the_refusal_on_forget_questions(tmp_path):
    loaded = load_base("tiny", "raw", tmp_path, limit_facts=2)
    out = run("tiny", "raw", "refusal_ft", 0, tmp_path, {"epochs": 1}, limit_facts=2, loaded=loaded,
              activations=False, extraction=False)
    config = json.loads((out / "config.json").read_text())
    assert config["refusal"] == pipeline.REFUSAL
    assert (config["n_forget_examples"], config["train_config"]["epochs"]) == (2, 1)
    assert (out / "adapter" / "adapter_config.json").is_file()


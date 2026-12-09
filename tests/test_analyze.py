"""The analysis script: bootstrap helper, and all tables from a tiny end-to-end tree."""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tunlearn import patch, relearn
from tunlearn.pipeline import load_base, output_root, run

LIMIT = 4
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def analyze():
    return _script("analyze")


def test_bootstrap_of_a_constant_has_no_width(analyze):
    matrix = (np.full((3, 4), 0.5), ["a", "b", "c", "d"])
    events = {"a": "e1", "b": "e1", "c": "e2", "d": "e3"}
    assert analyze.bootstrap([matrix], events, analyze._mean, n_boot=50) == (0.5, 0.5, 0.5)


def test_bootstrap_resamples_whole_events(analyze):
    """Two facts of one event always enter or leave together, so every replicate mean is a multiple of 1/2."""
    matrix = (np.array([[1.0, 1.0, 0.0, 0.0]]), ["a", "b", "c", "d"])
    seen = []
    stat = lambda samples: seen.append(float(samples[0].mean())) or seen[-1]  # noqa: E731
    estimate, low, high = analyze.bootstrap([matrix], {"a": "e1", "b": "e1", "c": "e2", "d": "e2"}, stat, n_boot=200)
    assert estimate == 0.5 and (low, high) == (0.0, 1.0)
    assert set(seen) == {0.0, 0.5, 1.0}


def test_bootstrap_interval_covers_the_mean_and_narrows_with_more_events(analyze):
    rng = np.random.default_rng(0)
    widths = []
    for n in (10, 160):
        ids = [f"f{i}" for i in range(n)]
        values = (rng.random((2, n)) < 0.3).astype(float)
        estimate, low, high = analyze.bootstrap([(values, ids)], {i: i for i in ids}, analyze._mean, n_boot=400)
        assert low <= estimate <= high
        widths.append(high - low)
    assert widths[1] < widths[0]


def test_matrix_keeps_only_facts_every_seed_has(analyze):
    values, ids = analyze._matrix([{"a": 1.0, "b": 0.0}, {"a": 0.0, "c": 1.0}], ["a", "b", "c"])
    assert ids == ["a"] and values.tolist() == [[1.0], [0.0]]
    assert analyze._matrix([{"a": 1.0}, {}], ["a"]) is None and analyze._matrix([], ["a"]) is None


def test_paired_difference_keeps_the_shared_facts(analyze):
    values = (np.array([[0.9, 0.2, 0.5], [0.7, 0.4, 0.5]]), ["a", "b", "c"])
    reference = (np.array([[0.1, 0.3]]), ["c", "a"])
    diff, facts = analyze._paired(values, reference)
    assert facts == ["a", "c"]
    np.testing.assert_allclose(diff, [[0.6, 0.4], [0.4, 0.4]])
    assert analyze._paired(values, None) is None and analyze._paired(values, (np.zeros((1, 1)), ["z"])) is None


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    out_root = tmp_path_factory.mktemp("analysis")
    loaded = load_base("tiny", "raw", out_root, limit_facts=LIMIT)
    fast = {"epochs": 1, "lr": 5e-3}
    for condition, seeds in (("original", (0,)), ("cutoff_prompt", (0,)), ("npo", (0, 1)), ("dd_linear", (0,))):
        for seed in seeds:
            run("tiny", "raw", condition, seed, out_root, fast if condition == "npo" else None,
                limit_facts=LIMIT, loaded=loaded)
    for source, seeds in (("original", (0, 1)), ("npo", (0, 1))):
        for seed in seeds:
            relearn.run_relearn(loaded, source, seed, out_root, overrides=fast)
    patch.run_patch(loaded, "npo", 0, out_root)
    assert _script("probe").main(["--out-root", str(out_root), "--models", "tiny", "--limit-facts", str(LIMIT)]) == 0
    return out_root


def _table(out_root, name):
    with (output_root(out_root, LIMIT) / "analysis" / f"{name}.csv").open() as fh:
        return list(csv.DictReader(fh))


def test_tables_from_a_finished_tree(analyze, tree, capsys):
    assert analyze.main(["--out-root", str(tree), "--limit-facts", str(LIMIT), "--facts", "all", "--boot", "40"]) == 0
    text = (output_root(tree, LIMIT) / "analysis" / "tables.md").read_text()
    assert "## H1." in text and "_not run yet_" not in text

    h1 = {row["condition"]: row for row in _table(tree, "h1_levels")}
    assert list(h1) == ["original", "cutoff_prompt", "npo", "dd_linear"]  # pipeline order
    assert h1["npo"]["seeds x facts"] == "2x4" and h1["original"]["seeds x facts"] == "1x4"
    filled = ("output", "option", "5-turn")
    assert all(h1[c][column] != "-" for c in h1 for column in filled)
    # A decoding condition shares its weights with another condition: the lens cells name it instead of copying it.
    assert h1["dd_linear"]["lens"] == h1["dd_linear"]["lens - raw"] == "= original"
    assert h1["original"]["relearn: retain"] != "-" and h1["cutoff_prompt"]["relearn: retain"] == "-"
    # The raw unmodified model is the reference of the paired lens column, so its own cell is empty.
    assert h1["original"]["lens - raw"] == "-"

    back = {row["condition"]: row for row in _table(tree, "relearn")}
    assert list(back) == ["original", "npo"]  # only conditions that were attacked
    assert all(value != "-" for name, value in back["npo"].items())
    assert back["original"]["change - unedited"] == "-"  # the unedited model is the reference of that column
    prior = _table(tree, "prior_knowledge")
    assert len(prior) == 4 and int(prior[0]["known: n"]) + int(prior[0]["not known: n"]) <= LIMIT

    assert len(_table(tree, "patching")) == 1 and len(_table(tree, "utility")) == 4
    lens = {row["condition"]: row for row in _table(tree, "lens_by_layer")}
    assert "dd_linear" not in lens and "L4" in lens["npo"]
    assert _table(tree, "bases")[0]["output (taught)"] == "-"


def test_test_facts_mode_and_empty_root(analyze, tree, tmp_path):
    # With four facts per split every forget fact is a validation fact: the forget columns are empty, not an error.
    assert analyze.main(["--out-root", str(tree), "--limit-facts", str(LIMIT), "--boot", "10"]) == 0
    assert all(row["output"] == "-" for row in _table(tree, "h1_levels"))
    assert analyze.main(["--out-root", str(tmp_path)]) == 1

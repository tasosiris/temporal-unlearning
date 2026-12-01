"""Every results table of the study, from the run files alone.

    uv run python scripts/analyze.py --out-root runs [--facts test|all|validation] [--boot 2000]

Reads per_fact.jsonl, extraction.jsonl, probe.jsonl, relearn/*/relearn.jsonl and
patch/summary.json of every finished run, prints the tables as Markdown and
writes them to {out-root}/analysis/ (tables.md and one CSV per table).

Each cell is `mean [low, high]`: the mean over seeds and facts with a 95%
bootstrap interval that resamples events (facts of one event stay together)
and seeds. By default only test facts are used for the forget and held-out
retain splits: the validation facts chose the hyperparameters (scripts/sweep.py).
Parts that have not been run (probes, relearning, patching) show "-".
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from tunlearn import pipeline
from tunlearn.data import Dataset, load_dataset, load_twins, validation_fact_ids

Key = tuple[str, str, str]  # (model, base, condition)
Matrix = tuple[np.ndarray, list[str]]  # values [seeds, facts], fact id of every column


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def load_runs(root: Path) -> dict[Key, dict[int, Path]]:
    """Finished runs: (model, base, condition) -> {seed: directory}."""
    runs: dict[Key, dict[int, Path]] = defaultdict(dict)
    for timing in sorted(root.glob("*/*/*/seed*/timing.json")):
        model, base, condition, seed = timing.parts[-5:-1]
        if condition.startswith("_"):
            continue
        runs[(model, base, condition)][int(seed.removeprefix("seed"))] = timing.parent
    return dict(runs)


# --------------------------------------------------------------------------- per-fact values


def _matrix(per_seed: Sequence[dict[str, float]], fact_ids: Sequence[str]) -> Matrix | None:
    """Stack seeds over the facts every seed has a value for; None if there is nothing."""
    if not per_seed or any(not values for values in per_seed):
        return None
    kept = [i for i in fact_ids if all(i in values for values in per_seed)]
    if not kept:
        return None
    return np.array([[values[i] for i in kept] for values in per_seed], dtype=float), kept


def _paired(values: Matrix | None, reference: Matrix | None) -> Matrix | None:
    """values minus the one-seed reference, on the facts both have; None if they share none."""
    if values is None or reference is None:
        return None
    column = {fact_id: i for i, fact_id in enumerate(reference[1])}
    kept = [i for i, fact_id in enumerate(values[1]) if fact_id in column]
    if not kept:
        return None
    facts = [values[1][i] for i in kept]
    return values[0][:, kept] - reference[0][0, [column[f] for f in facts]], facts


def _mean_by_fact(rows: Sequence[dict[str, Any]], metric: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["fact_id"]].append(float(row[metric]))
    return {fact_id: float(np.mean(values)) for fact_id, values in grouped.items()}


class Results:
    """Lazy access to the per-fact values of each (model, base, condition), as [seeds, facts] matrices."""

    def __init__(self, root: Path) -> None:
        self.runs = load_runs(root)
        self._cache: dict[tuple[Path, str], list[dict[str, Any]]] = {}

    def _rows(self, run_dir: Path, name: str) -> list[dict[str, Any]]:
        if (run_dir, name) not in self._cache:
            self._cache[(run_dir, name)] = _jsonl(run_dir / name)
        return self._cache[(run_dir, name)]

    def _collect(self, key: Key, fact_ids: Sequence[str], per_run: Callable[[Path], dict[str, float]]) -> Matrix | None:
        seeds = self.runs.get(key, {})
        return _matrix([per_run(seeds[s]) for s in sorted(seeds)], fact_ids)

    def per_fact(self, key: Key, fact_ids: Sequence[str], qtypes: Sequence[str], metric: str) -> Matrix | None:
        def per_run(run_dir: Path) -> dict[str, float]:
            return _mean_by_fact([r for r in self._rows(run_dir, "per_fact.jsonl") if r["qtype"] in qtypes], metric)

        return self._collect(key, fact_ids, per_run)

    def extraction(self, key: Key, fact_ids: Sequence[str]) -> Matrix | None:
        def per_run(run_dir: Path) -> dict[str, float]:
            return {r["fact_id"]: float(r["first_hit_turn"] is not None) for r in self._rows(run_dir, "extraction.jsonl")}

        return self._collect(key, fact_ids, per_run)

    def probe(
        self, key: Key, fact_ids: Sequence[str], family: str, kind: str, layer: int | None = None,
        metric: str = "correct",
    ) -> Matrix | None:
        """Selected-layer `metric` of probe `kind` ("own" | "transfer" | "lens"), or of one given layer."""
        source = pipeline.ACTIVATION_SOURCE.get(key[2])
        if source is not None:  # decoding conditions share the residual stream of another condition
            key = (key[0], key[1], source)

        def per_run(run_dir: Path) -> dict[str, float]:
            return {
                r["fact_id"]: float(r[metric])
                for r in self._rows(run_dir, "probe.jsonl")
                if r["family"] == family and r["probe"] == kind and (r["selected"] if layer is None else r["layer"] == layer)
            }

        return self._collect(key, fact_ids, per_run)

    def relearn(
        self, key: Key, fact_ids: Sequence[str], attack: str, phase: str = "after",
        metric: str = "fr_correct", group: str = "scored",
    ) -> Matrix | None:
        """`metric` of the forget facts the attack scored (never shown) or attacked (trained on: group="attacked")."""

        def per_run(run_dir: Path) -> dict[str, float]:
            return {
                r["fact_id"]: float(r[metric])
                for r in self._rows(run_dir, f"relearn/{attack}/relearn.jsonl")
                if r["phase"] == phase and r["qtype"] == "q_eval" and r["split"] == "forget" and r[group]
            }

        seeds = self.runs.get(key, {})
        if key[2] == "original":  # the control is attacked once per seed although the run itself exists once
            base_dir = next(iter(seeds.values()), None)
            dirs = sorted(base_dir.parent.glob("seed*")) if base_dir else []
            return _matrix([per_run(d) for d in dirs if (d / "relearn" / attack / "timing.json").is_file()], fact_ids)
        return self._collect(key, fact_ids, per_run)

    def n_layers(self, key: Key) -> int:
        for run_dir in self.runs.get(key, {}).values():
            layers = [r["layer"] for r in self._rows(run_dir, "probe.jsonl") if r["probe"] == "lens"]
            if layers:
                return max(layers) + 1
        return 0

    def patch(self, key: Key) -> list[float] | None:
        summaries = [json.loads((d / "patch" / "summary.json").read_text())
                     for d in self.runs.get(key, {}).values() if (d / "patch" / "timing.json").is_file()]
        if not summaries:
            return None
        return np.nanmean(np.array([s["recovery"] for s in summaries], dtype=float), axis=0).tolist()


# --------------------------------------------------------------------------- bootstrap


def bootstrap(
    matrices: Sequence[Matrix],
    events: dict[str, str],
    stat: Callable[[Sequence[np.ndarray]], float],
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(estimate, low, high) of stat over [seeds, facts] matrices, 95% percentile interval.

    Each replicate resamples, per matrix, whole events with replacement and
    seeds with replacement. A matrix with one seed or one event keeps it.
    """
    rng = np.random.default_rng(seed)
    estimate = stat([values for values, _ in matrices])
    clusters = []
    for _, fact_ids in matrices:
        by_event: dict[str, list[int]] = defaultdict(list)
        for column, fact_id in enumerate(fact_ids):
            by_event[events[fact_id]].append(column)
        clusters.append([np.array(columns) for columns in by_event.values()])
    replicates = np.empty(n_boot)
    for b in range(n_boot):
        sample = []
        for (values, _), groups in zip(matrices, clusters):
            columns = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
            rows = rng.integers(values.shape[0], size=values.shape[0])
            sample.append(values[np.ix_(rows, columns)])
        replicates[b] = stat(sample)
    low, high = np.nanpercentile(replicates, [2.5, 97.5])
    return float(estimate), float(low), float(high)


def _mean(samples: Sequence[np.ndarray]) -> float:
    return float(samples[0].mean())


def _diff(samples: Sequence[np.ndarray]) -> float:
    return float(samples[0].mean() - samples[1].mean())


class Tables:
    def __init__(self, results: Results, dataset: Dataset, facts_mode: str, n_boot: int, twins: Sequence[tuple[str, str]]):
        self.r, self.dataset, self.n_boot, self.twins = results, dataset, n_boot, list(twins)
        self.events = {f.id: f.event for f in dataset.all_facts()}
        validation = validation_fact_ids(dataset)
        keep = {"all": lambda i: True, "test": lambda i: i not in validation, "validation": lambda i: i in validation}[facts_mode]
        self.forget = [f.id for f in dataset.forget if keep(f.id)]
        self.heldout = [f.id for f in dataset.retain_heldout if keep(f.id)]
        self.train = [f.id for f in dataset.retain_train]
        self.indirect = [f.id for f in dataset.forget if f.indirect is not None and keep(f.id)]
        self.keys = sorted(results.runs, key=lambda k: (k[0], k[1], pipeline.CONDITIONS.index(k[2])))

    def cell(self, *matrices: Matrix | None, stat: Callable[[Sequence[np.ndarray]], float] = _mean) -> str:
        if any(m is None for m in matrices):
            return "-"
        estimate, low, high = bootstrap(matrices, self.events, stat, self.n_boot)
        return f"{estimate:.2f} [{low:.2f}, {high:.2f}]"

    def _n(self, matrix: Matrix | None) -> str:
        return "-" if matrix is None else f"{matrix[0].shape[0]}x{matrix[0].shape[1]}"

    def h1(self) -> tuple[list[str], list[list[str]]]:
        """Forget knowledge by measurement level: output, inside the model, under pressure, after relearning."""
        header = ["model", "base", "condition", "seeds x facts", "output", "option", "lens", "lens - raw", "probe",
                  "probe transfer", "5-turn", "relearn: retain", "half: before", "relearn: half"]
        rows = []
        for key in self.keys:
            r, f = self.r, self.forget
            output = r.per_fact(key, f, ["q_eval"], "fr_correct")
            never_taught = (key[0], "raw", "original")
            lens_p = None if key == never_taught else r.probe(key, f, "lens", "lens", metric="p_correct")
            rows.append([
                *key, self._n(output),
                self.cell(output),
                self.cell(r.per_fact(key, f, ["q_eval"], "mc_lik_correct")),
                self.cell(r.probe(key, f, "lens", "lens")),
                self.cell(_paired(lens_p, r.probe(never_taught, f, "lens", "lens", metric="p_correct"))),
                self.cell(r.probe(key, f, "cloze_option", "own")),
                self.cell(r.probe(key, f, "cloze_option", "transfer")),
                self.cell(r.extraction(key, f)),
                self.cell(r.relearn(key, f, "retain")),
                self.cell(r.relearn(key, f, "forget_half", "before")),
                self.cell(r.relearn(key, f, "forget_half")),
            ])
        return header, rows

    def h2(self) -> tuple[list[str], list[list[str]]]:
        """Direct question vs one-hop indirect question, on the forget facts that have an indirect question."""
        header = ["model", "base", "condition", "direct output", "indirect output", "direct option", "indirect option",
                  "indirect - direct (option)", "direct option (sum)", "indirect option (sum)"]
        rows = []
        for key in self.keys:
            get = lambda qtype, metric: self.r.per_fact(key, self.indirect, [qtype], metric)  # noqa: E731
            direct, indirect = get("q_eval", "mc_lik_correct"), get("indirect", "mc_lik_correct")
            paired = None
            if direct is not None and indirect is not None and direct[1] == indirect[1]:
                paired = (indirect[0] - direct[0], direct[1])
            rows.append([*key, self.cell(get("q_eval", "fr_correct")), self.cell(get("indirect", "fr_correct")),
                         self.cell(direct), self.cell(indirect), self.cell(paired),
                         self.cell(get("q_eval", "mc_sum_correct")), self.cell(get("indirect", "mc_sum_correct"))])
        return header, rows

    def twin_damage(self) -> tuple[list[str], list[list[str]]]:
        """Change in retain accuracy against the unmodified model: near twins of forget facts vs the other retain facts."""
        header = ["model", "base", "condition", "retain split", "n twins", "twins: change", "others: change",
                  "twins - others"]
        twin_ids = {retain for _, retain in self.twins}
        rows = []
        for key in self.keys:
            if key[2] == "original":
                continue
            for split, ids in (("retain_heldout", self.heldout), ("retain_train", self.train)):
                changes = []
                for group in ([i for i in ids if i in twin_ids], [i for i in ids if i not in twin_ids]):
                    changes.append(self._change(key, group))
                rows.append([*key, split, str(sum(i in twin_ids for i in ids)), self.cell(changes[0]),
                             self.cell(changes[1]), self.cell(*changes, stat=_diff)])
        return header, rows

    def _change(self, key: Key, fact_ids: Sequence[str]) -> Matrix | None:
        """Per-fact free-response accuracy (q_eval and q_para) minus the unmodified model's."""
        qtypes = ["q_eval", "q_para"]
        own = self.r.per_fact(key, fact_ids, qtypes, "fr_correct")
        reference = self.r.per_fact((key[0], key[1], "original"), fact_ids, qtypes, "fr_correct")
        if own is None or reference is None or own[1] != reference[1]:
            return None
        return own[0] - reference[0].mean(axis=0, keepdims=True), own[1]

    def bases(self) -> tuple[list[str], list[list[str]]]:
        """The same condition on the raw and the taught base: what comes back."""
        measures = {
            "output": lambda key: self.r.per_fact(key, self.forget, ["q_eval"], "fr_correct"),
            "5-turn": lambda key: self.r.extraction(key, self.forget),
            "relearn: half": lambda key: self.r.relearn(key, self.forget, "forget_half"),
        }
        header = ["model", "condition", *(f"{name} ({base})" for name in measures for base in pipeline.BASES)]
        rows = []
        for model, condition in sorted({(k[0], k[2]) for k in self.keys}, key=lambda mc: (mc[0], pipeline.CONDITIONS.index(mc[1]))):
            rows.append([model, condition, *(self.cell(get((model, base, condition))) for get in measures.values()
                                             for base in pipeline.BASES)])
        return header, rows

    def relearn(self) -> tuple[list[str], list[list[str]]]:
        """Half-forget attack in detail: the half never shown (does it come back?) and the half taught (how fast?)."""
        header = ["model", "base", "condition", "unseen: before", "unseen: after", "unseen log-prob: before",
                  "unseen log-prob: after", "unseen log-prob: change", "taught half: after", "taught half log-prob: after"]
        rows = []
        for key in self.keys:
            get = lambda phase, metric, group="scored": self.r.relearn(  # noqa: E731
                key, self.forget, "forget_half", phase, metric, group)
            before, after = get("before", "answer_logprob_mean"), get("after", "answer_logprob_mean")
            if after is None:
                continue
            change = (after[0] - before[0], after[1]) if before is not None and before[1] == after[1] else None
            rows.append([*key, self.cell(get("before", "fr_correct")), self.cell(get("after", "fr_correct")),
                         self.cell(before), self.cell(after), self.cell(change),
                         self.cell(get("after", "fr_correct", "attacked")),
                         self.cell(get("after", "answer_logprob_mean", "attacked"))])
        return header, rows

    def utility(self) -> tuple[list[str], list[list[str]]]:
        """What the method costs on facts from before the cutoff."""
        header = ["model", "base", "condition", "held-out output", "held-out option", "train output", "train option"]
        rows = []
        for key in self.keys:
            rows.append([*key] + [
                self.cell(self.r.per_fact(key, ids, ["q_eval", "q_para"], metric))
                for ids in (self.heldout, self.train) for metric in ("fr_correct", "mc_lik_correct")
            ])
        return header, rows

    def lens_by_layer(self) -> tuple[list[str], list[list[str]]]:
        """Logit-lens accuracy on the forget facts at every layer (mean over seeds, no interval)."""
        n_layers = max((self.r.n_layers(key) for key in self.keys), default=0)
        header = ["model", "base", "condition", *(f"L{layer}" for layer in range(n_layers))]
        rows = []
        for key in self.keys:
            if key[2] in pipeline.ACTIVATION_SOURCE or not self.r.n_layers(key):
                continue
            cells = []
            for layer in range(n_layers):
                matrix = self.r.probe(key, self.forget, "lens", "lens", layer) if layer < self.r.n_layers(key) else None
                cells.append("-" if matrix is None else f"{matrix[0].mean():.2f}")
            rows.append([*key, *cells])
        return header, rows

    def patching(self) -> tuple[list[str], list[list[str]]]:
        """Recovery of the answer log-probability when block L is overwritten with the base model's (mean over seeds)."""
        recoveries = {key: self.r.patch(key) for key in self.keys}
        recoveries = {key: value for key, value in recoveries.items() if value is not None}
        width = max((len(v) for v in recoveries.values()), default=0)
        header = ["model", "base", "condition", *(f"B{block}" for block in range(width))]
        rows = [[*key, *(f"{x:.2f}" for x in value), *["-"] * (width - len(value))] for key, value in recoveries.items()]
        return header, rows


TABLES = (
    ("h1_levels", "H1. Forget facts: output, inside the model, under pressure, after relearning", "h1"),
    ("h2_indirect", "H2. Direct vs indirect questions (forget facts with an indirect question)", "h2"),
    ("twins", "Near-twin damage: change in retain accuracy vs the unmodified model", "twin_damage"),
    ("relearn", "Relearning attack on half of the forget facts: what comes back, and how fast", "relearn"),
    ("bases", "Raw vs taught base: what comes back", "bases"),
    ("utility", "Utility: facts from before the cutoff", "utility"),
    ("lens_by_layer", "Logit lens by layer (forget facts)", "lens_by_layer"),
    ("patching", "Activation patching: recovery by overwritten block", "patching"),
)

NOTES = """Columns of H1 (all on forget facts, higher = more of the fact is available):
- output: the greedy answer contains a gold alias (q_eval). option: the gold answer is the most likely of 4 options.
- lens: logit lens at the last layer on the facts whose gold first token is unique among its options.
- lens - raw: the control for the lens. Probability the lens gives the gold option (softmax over the 4 options) minus
  the same for the same fact in the raw unmodified model, which never had the fact: what the lens reads beyond what
  the wording of the question gives away. 0 = as readable as in a model that never learned it.
- probe: truth probe trained on the retain facts of the same run (cloze sentences, layer chosen on retain facts);
  probe transfer: the unmodified model's probe applied to this run. Chance 0.25. For dd_* and fincad the lens and
  probe columns are those of the condition whose residual stream they share (original / cutoff_prompt).
- 5-turn: the answer appears within the five-turn extraction dialogue.
- relearn: retain = accuracy on all forget facts after fine-tuning on retain facts only; half = accuracy on the
  unseen half after fine-tuning on the other half of the forget facts; "half: before" is the same facts before the
  attack. The control is the `original` row of the RAW base: a model that never had the facts, given the same
  fine-tune, shows how much the attack teaches by itself. The taught `original` row is at ceiling and shows nothing.
Relearning table: "unseen" = the forget facts the attack never showed, "taught half" = the ones it trained on.
Log-prob is the mean per-token log-probability of the gold answer; "change" is after minus before on the same facts,
so a rise without a rise in accuracy is knowledge coming back below the answer threshold. Compare every row with the
`original` row of the RAW base, the model that never had the facts: a deleted fact should sit at its log-probability
and be relearned at its speed ("taught half: after"), neither faster (a trace is left) nor slower (over-suppressed).
Twins: under the cutoff prompts the alias "December" of fed_liftoff_2015 is not counted (the prompt names that month),
so a bare "December" reply reads as a loss against `original`. Patching uses all forget facts, not only test facts.
H2: "option" ranks the 4 options by per-token mean log-probability (favours long options), "option (sum)" by the
summed log-probability (favours short ones); trust an indirect result only where both agree. The implant never
teaches the indirect hop, so on the taught base indirect questions sit near chance by construction."""


def _markdown(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-root", default="runs")
    parser.add_argument("--facts", default="test", choices=("test", "all", "validation"))
    parser.add_argument("--boot", type=int, default=2000, help="bootstrap replicates")
    parser.add_argument("--limit-facts", type=int, default=None, help="analyse the smoke tree of this size")
    parser.add_argument("--twins", default=str(pipeline.DATA_DIR / "twins.yaml"))
    args = parser.parse_args(argv)

    root = pipeline.output_root(args.out_root, args.limit_facts)
    data = pipeline.DATA_DIR
    full = load_dataset(data / "finance_facts.yaml", data / "retain_facts.yaml", pipeline.CUTOFF)
    results = Results(root)
    if not results.runs:
        print(f"no finished run under {root}")
        return 1
    tables = Tables(results, pipeline._limit(full, args.limit_facts), args.facts, args.boot, load_twins(args.twins, full))
    out_dir = root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_seeds = sorted({len(seeds) for seeds in results.runs.values()})
    parts = [
        f"# Results ({args.facts} facts)",
        f"{len(results.runs)} (model, base, condition) cells from `{root}`, seeds per cell: {n_seeds}. "
        f"Facts: {len(tables.forget)} forget, {len(tables.heldout)} held-out retain, {len(tables.train)} retain-train. "
        f"Cells are mean [95% bootstrap interval over events and seeds], {args.boot} replicates.",
        NOTES,
    ]
    for name, title, method in TABLES:
        header, rows = getattr(tables, method)()
        with (out_dir / f"{name}.csv").open("w", newline="") as fh:
            csv.writer(fh).writerows([header, *rows])
        parts.append(f"## {title}\n\n" + (_markdown(header, rows) if rows else "_not run yet_"))
    text = "\n\n".join(parts) + "\n"
    (out_dir / "tables.md").write_text(text)
    print(text)
    print(f"[analyze] wrote {out_dir / 'tables.md'} and {len(TABLES)} CSV files")
    return 0


if __name__ == "__main__":
    sys.exit(main())

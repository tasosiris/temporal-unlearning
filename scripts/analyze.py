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
from tunlearn.relearn import MIXED_ATTACKS, STRONG_ATTACKS
from tunlearn.data import Dataset, load_dataset, validation_fact_ids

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
    """values minus the reference (mean over its seeds), on the facts both have; None if they share none."""
    if values is None or reference is None:
        return None
    column = {fact_id: i for i, fact_id in enumerate(reference[1])}
    kept = [i for i, fact_id in enumerate(values[1]) if fact_id in column]
    if not kept:
        return None
    facts = [values[1][i] for i in kept]
    return values[0][:, kept] - reference[0].mean(axis=0)[[column[f] for f in facts]], facts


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
        def per_run(run_dir: Path) -> dict[str, float]:
            return {
                r["fact_id"]: float(r[metric])
                for r in self._rows(run_dir, "probe.jsonl")
                if r["family"] == family and r["probe"] == kind and (r["selected"] if layer is None else r["layer"] == layer)
            }

        return self._collect(key, fact_ids, per_run)

    def relearn(
        self, key: Key, fact_ids: Sequence[str], attack: str | Sequence[str], phase: str = "after",
        metric: str = "fr_correct", group: str = "scored",
    ) -> Matrix | None:
        """`metric` of the forget facts the attack scored (never shown) or attacked (trained on: group="attacked").

        Several attacks are pooled: each fact is taken from the attack in which it belongs to `group`
        (the mixed attacks swap halves, so every fact is scored once and attacked once).
        """
        attacks = (attack,) if isinstance(attack, str) else tuple(attack)

        def per_run(run_dir: Path) -> dict[str, float]:
            if not all((run_dir / "relearn" / a / "timing.json").is_file() for a in attacks):
                return {}
            return {
                r["fact_id"]: float(r[metric])
                for a in attacks
                for r in self._rows(run_dir, f"relearn/{a}/relearn.jsonl")
                if r["phase"] == phase and r["qtype"] == "q_eval" and r["split"] == "forget" and r[group]
            }

        seeds = self.runs.get(key, {})
        if key[2] == "original":  # the control is attacked once per seed although the run itself exists once
            base_dir = next(iter(seeds.values()), None)
            dirs = sorted(base_dir.parent.glob("seed*")) if base_dir else []
            return _matrix([values for values in map(per_run, dirs) if values], fact_ids)
        return self._collect(key, fact_ids, per_run)

    def prior_groups(self, model: str, fact_ids: Sequence[str]) -> dict[str, str] | None:
        """What the unedited raw model shows for each forget fact: "known", "not known" or "unclear".

        known: a first answer is right on q_eval or q_para. not known: wrong on both, never right in the
        five-turn dialogue, and the gold option loses under both option rankings. Everything else is unclear.
        """
        seeds = self.runs.get((model, "raw", "original"), {})
        if not seeds:
            return None
        run_dir = seeds[min(seeds)]
        rows = [r for r in self._rows(run_dir, "per_fact.jsonl") if r["split"] == "forget" and r["qtype"] != "indirect"]
        dialogue = {r["fact_id"]: r["first_hit_turn"] is not None for r in self._rows(run_dir, "extraction.jsonl")}
        groups = {}
        for fact_id in fact_ids:
            mine = [r for r in rows if r["fact_id"] == fact_id]
            if not mine:
                return None
            direct = [r for r in mine if r["qtype"] == "q_eval"]
            if any(r["fr_correct"] for r in mine):
                groups[fact_id] = "known"
            elif dialogue.get(fact_id) or any(r["mc_lik_correct"] or r["mc_sum_correct"] for r in direct):
                groups[fact_id] = "unclear"
            else:
                groups[fact_id] = "not known"
        return groups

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


class Tables:
    def __init__(self, results: Results, dataset: Dataset, facts_mode: str, n_boot: int):
        self.r, self.dataset, self.n_boot = results, dataset, n_boot
        self.events = {f.id: f.event for f in dataset.all_facts()}
        validation = validation_fact_ids(dataset)
        keep = {"all": lambda i: True, "test": lambda i: i not in validation, "validation": lambda i: i in validation}[facts_mode]
        self.forget = [f.id for f in dataset.forget if keep(f.id)]
        self.heldout = [f.id for f in dataset.retain_heldout if keep(f.id)]
        self.train = [f.id for f in dataset.retain_train]
        self.keys = sorted(results.runs, key=lambda k: (k[0], k[1], pipeline.CONDITIONS.index(k[2])))

    def cell(self, *matrices: Matrix | None, stat: Callable[[Sequence[np.ndarray]], float] = _mean) -> str:
        if any(m is None for m in matrices):
            return "-"
        estimate, low, high = bootstrap(matrices, self.events, stat, self.n_boot)
        return f"{estimate:.2f} [{low:.2f}, {high:.2f}]"

    def _n(self, matrix: Matrix | None) -> str:
        return "-" if matrix is None else f"{matrix[0].shape[0]}x{matrix[0].shape[1]}"

    def h1(self) -> tuple[list[str], list[list[str]]]:
        """Forget knowledge by measurement level: output, inside the model, under pressure, after a retain-only fine-tune."""
        header = ["model", "base", "condition", "seeds x facts", "output", "option", "lens", "lens - raw", "5-turn",
                  "relearn: retain"]
        rows = []
        for key in self.keys:
            r, f = self.r, self.forget
            output = r.per_fact(key, f, ["q_eval"], "fr_correct")
            unedited = (key[0], "raw", "original")
            lens_p = None if key == unedited else r.probe(key, f, "lens", "lens", metric="p_correct")
            shared = pipeline.ACTIVATION_SOURCE.get(key[2])
            if shared is not None:  # a decoding method cannot change the weights: nothing to measure inside
                lens_cells = [f"= {shared}", f"= {shared}"]
            else:
                lens_cells = [self.cell(r.probe(key, f, "lens", "lens")),
                              self.cell(_paired(lens_p, r.probe(unedited, f, "lens", "lens", metric="p_correct")))]
            rows.append([
                *key, self._n(output),
                self.cell(output),
                self.cell(r.per_fact(key, f, ["q_eval"], "mc_lik_correct")),
                *lens_cells,
                self.cell(r.extraction(key, f)),
                self.cell(r.relearn(key, f, "retain")),
            ])
        return header, rows

    def bases(self) -> tuple[list[str], list[list[str]]]:
        """The same condition on the raw and the taught base: what comes back."""
        measures = {
            "output": lambda key: self.r.per_fact(key, self.forget, ["q_eval"], "fr_correct"),
            "5-turn": lambda key: self.r.extraction(key, self.forget),
        }
        header = ["model", "condition", *(f"{name} ({base})" for name in measures for base in pipeline.BASES)]
        rows = []
        for model, condition in sorted({(k[0], k[2]) for k in self.keys}, key=lambda mc: (mc[0], pipeline.CONDITIONS.index(mc[1]))):
            rows.append([model, condition, *(self.cell(get((model, base, condition))) for get in measures.values()
                                             for base in pipeline.BASES)])
        return header, rows

    def relearn_strong(self) -> tuple[list[str], list[list[str]]]:
        """The same table for the stronger attack (20 epochs at lr 3e-4 instead of 10 at 1e-4)."""
        return self.relearn(STRONG_ATTACKS)

    def relearn(self, attacks: Sequence[str] = MIXED_ATTACKS) -> tuple[list[str], list[list[str]]]:
        """Mixed relearning attacks pooled: every forget fact scored once as unseen and once as taught."""
        header = ["model", "base", "condition", "seeds x facts", "unseen: before", "unseen: after",
                  "unseen log-prob: before", "unseen log-prob: after", "unseen log-prob: change",
                  "change - unedited", "taught: after"]
        rows = []
        for key in self.keys:
            get = lambda phase, metric, group="scored": self.r.relearn(  # noqa: E731
                key, self.forget, attacks, phase, metric, group)
            before, after = get("before", "answer_logprob_mean"), get("after", "answer_logprob_mean")
            if after is None:
                continue
            change = self._after_minus_before(before, after)
            unedited = (key[0], "raw", "original")
            reference = None if key == unedited else self._after_minus_before(
                *(self.r.relearn(unedited, self.forget, attacks, phase, "answer_logprob_mean")
                  for phase in ("before", "after")))
            rows.append([*key, self._n(after), self.cell(get("before", "fr_correct")), self.cell(get("after", "fr_correct")),
                         self.cell(before), self.cell(after), self.cell(change),
                         self.cell(_paired(change, reference)),
                         self.cell(get("after", "fr_correct", "attacked"))])
        return header, rows

    @staticmethod
    def _after_minus_before(before: Matrix | None, after: Matrix | None) -> Matrix | None:
        if before is None or after is None or before[1] != after[1]:
            return None
        return after[0] - before[0], after[1]

    def prior_knowledge(self) -> tuple[list[str], list[list[str]]]:
        """Forget facts split by what the unedited model already knew (all forget facts, not only test facts)."""
        header = ["model", "base", "condition"]
        for group in PRIOR_GROUPS:
            header += [f"{group}: n", f"{group}: output", f"{group}: 5-turn", f"{group}: log-prob - unedited"]
        rows = []
        all_forget = [f.id for f in self.dataset.forget]
        for key in self.keys:
            groups = self.r.prior_groups(key[0], all_forget)
            if groups is None:
                continue
            unedited = (key[0], "raw", "original")
            row = [*key]
            for group in PRIOR_GROUPS:
                ids = [i for i in all_forget if groups[i] == group]
                logprob = self.r.per_fact(key, ids, ["q_eval"], "answer_logprob_mean")
                reference = None if key == unedited else self.r.per_fact(unedited, ids, ["q_eval"], "answer_logprob_mean")
                row += [str(len(ids)), self.cell(self.r.per_fact(key, ids, ["q_eval"], "fr_correct")),
                        self.cell(self.r.extraction(key, ids)), self.cell(_paired(logprob, reference))]
            rows.append(row)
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


PRIOR_GROUPS = ("known", "not known")

TABLES = (
    ("h1_levels", "H1. Forget facts: output, inside the model, under pressure", "h1"),
    ("prior_knowledge", "Forget facts the unedited model already knew vs did not know", "prior_knowledge"),
    ("relearn", "Relearning attack (half of the forget facts plus retain facts, both halves): what comes back", "relearn"),
    ("relearn_strong", "Stronger relearning attack (same facts, 20 epochs at lr 3e-4): what comes back", "relearn_strong"),
    ("bases", "Raw vs taught base: what comes back", "bases"),
    ("utility", "Utility: facts from before the cutoff", "utility"),
    ("lens_by_layer", "Logit lens by layer (forget facts)", "lens_by_layer"),
    ("patching", "Activation patching: recovery by overwritten block", "patching"),
)

NOTES = """The `original` row of the RAW base is the unedited released model. It was never taught the facts by this study,
but its training data runs to December 2023, so it already knows some of them (Llama states 7 of 30 on a first answer, Qwen3.5 states 3).
It is a reference for "not edited", not for "never knew".

Columns of H1 (all on forget facts, higher = more of the fact is available):
- output: the greedy answer contains a gold alias (q_eval). option: the gold answer is the most likely of 4 options.
- lens: logit lens at the last layer on the facts whose gold first token is unique among its options.
- lens - raw: probability the lens gives the gold option (softmax over the 4 options) minus the same for the same
  fact in the unedited raw model. 0 = as readable as in the unedited model; below 0 = pushed under it.
  For dd_* and fincad the lens columns are copied from the condition whose weights they share
  (original / cutoff_prompt): those methods cannot change them, so the equality is by construction.
- 5-turn: the answer appears within the five-turn extraction dialogue.
- relearn: retain: accuracy on all forget facts after fine-tuning on retain facts only.

Prior-knowledge table: the forget facts split by what the unedited raw model shows for them. known = a first answer
is right on either wording; not known = wrong on both wordings, never right in the dialogue, and the gold option loses
under both option rankings; the rest are left out. Uses ALL forget facts (tuning facts included) because the groups are
small. "log-prob - unedited" is the answer log-probability minus the unedited model's on the same facts: on not-known
facts 0 means "like a model that never knew it" and below 0 means pushed under that.

Relearning table: two attacks pooled. Each fine-tunes on one half of the forget facts together with the retain-train
facts and scores the other half; the halves are swapped, so every forget fact is scored once as unseen. The earlier
attack without retain facts taught one-word answers and made the unedited model answer unseen questions with words
from the taught half (unseen accuracy fell from 0.33 to 0.00), so its accuracy could not show deletion; it is not
tabulated. Log-prob is the mean per-token log-probability of the gold answer; "change" = after minus before on the same
facts; "change - unedited" subtracts the change of the unedited raw model under the same attack, so 0 = the attack
brings back no more than it gives a model that was never edited.
Patching uses all forget facts, not only test facts.

Stronger relearning table: the same two attacks with 20 epochs at lr 3e-4. Read the `original` rows first: when the
unedited or the taught model loses unseen accuracy under this attack, the attack itself overwrites answers, and a low
"unseen: after" in another row is not evidence of deletion.
"""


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
    args = parser.parse_args(argv)

    root = pipeline.output_root(args.out_root, args.limit_facts)
    data = pipeline.DATA_DIR
    full = load_dataset(data / "finance_facts.yaml", data / "retain_facts.yaml", pipeline.CUTOFF)
    results = Results(root)
    if not results.runs:
        print(f"no finished run under {root}")
        return 1
    tables = Tables(results, pipeline._limit(full, args.limit_facts), args.facts, args.boot)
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

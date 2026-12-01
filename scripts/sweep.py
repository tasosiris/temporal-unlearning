"""Tune lr and epochs of NPO, SimNPO and RMU on validation facts, and write configs/tuned.json.

    uv run python scripts/sweep.py --models llama qwen35 --skip-existing     # run the grid, then select
    uv run python scripts/sweep.py --select-only                             # only re-read the runs and select

Every configuration is one pipeline run (no activations, no extraction) under
{sweep-root}/{method}_{setting}/, on the taught base, seed 0; the unmodified
model goes to {sweep-root}/baseline/. NPO and SimNPO are tuned over lr x epochs.
RMU is tuned over retain weight x epochs: its balance between steering the
forget activations and pinning the retain activations is what decides whether
it unlearns at all or wrecks the retain facts, far more than the step size. The implant is shared with
--out-root, so the sweep tunes on the same taught model the final grid uses.

Selection rule, fixed before any run: among the configurations whose validation
retain accuracy is at least 90% of the unmodified model's, take the lowest
validation forget accuracy. Ties: lower forget option probability, then higher
retain accuracy, then the milder setting (fewer epochs, lower lr, higher retain
weight). If no configuration passes,
the one with the highest retain accuracy is taken and flagged. Accuracy is
free-response correctness over q_eval and q_para; validation facts are
tunlearn.data.validation_fact_ids, test facts are never read here.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

from tunlearn import pipeline
from tunlearn.data import Dataset, load_dataset, validation_fact_ids

METHODS = pipeline.WEIGHT_EDITS
LRS = (2e-5, 5e-5, 1e-4)
EPOCHS = (3, 5, 10)
RMU_RETAIN_WEIGHTS = (100.0, 300.0, 1200.0)
ALPHAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
SETTING_KEYS = ("lr", "epochs", "retain_weight", "alpha")
_SHORT = {"lr": "lr", "epochs": "ep", "retain_weight": "rw", "alpha": "a"}
RETAIN_FRACTION = 0.9
SEED = 0
_QTYPES = ("q_eval", "q_para")


def settings(method: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    """The grid of one method: TrainConfig overrides, one dict per configuration."""
    if method == "rmu":
        return [{"retain_weight": w, "epochs": e} for w in args.rmu_retain_weights for e in args.epochs]
    if method in pipeline.FORGET_VECTOR_TERMS:
        return [{"alpha": a} for a in args.alphas]
    return [{"lr": lr, "epochs": e} for lr in args.lrs for e in args.epochs]


def config_id(method: str, setting: dict[str, Any]) -> str:
    return method + "".join(f"_{_SHORT[key]}{value:g}" for key, value in setting.items())


def _mildness(row: dict[str, Any]) -> tuple[float, float, float, float]:
    """Smaller = a gentler intervention: fewer epochs, lower lr, higher retain weight, smaller alpha."""
    return (row.get("epochs") or 0, row.get("lr") or 0.0, -(row.get("retain_weight") or 0.0), row.get("alpha") or 0.0)


def _run_dir(sweep_root: Path, config: str, limit: int | None, model: str, base: str, condition: str) -> Path:
    return pipeline.run_dir(pipeline.output_root(sweep_root / config, limit), model, base, condition, SEED)


def sweep_model(model: str, args: argparse.Namespace) -> list[str]:
    """Run the baseline and every missing configuration for one model; returns the names of failed runs."""
    sweep_root = Path(args.sweep_root)
    jobs = [("baseline", "original", {})]
    jobs += [(config_id(method, setting), method, setting) for method in args.methods for setting in settings(method, args)]
    if args.skip_existing:
        jobs = [
            j for j in jobs
            if not (_run_dir(sweep_root, j[0], args.limit_facts, model, args.base, j[1]) / "timing.json").is_file()
        ]
    if not jobs:
        print(f"[sweep] {model}/{args.base}: nothing to do", flush=True)
        return []
    loaded = pipeline.load_base(model, args.base, args.out_root, limit_facts=args.limit_facts)
    print(f"[sweep] {model}/{args.base} loaded on {loaded.device} in {loaded.load_seconds:.0f}s", flush=True)
    failed = []
    for config, condition, overrides in jobs:
        print(f"[sweep] {model}/{config} ...", flush=True)
        try:
            out = pipeline.run(
                model, args.base, condition, SEED, sweep_root / config, overrides,
                activations=False, extraction=False, limit_facts=args.limit_facts, loaded=loaded,
            )
            shutil.rmtree(out / "adapter", ignore_errors=True)  # only the metrics are needed
        except Exception:
            traceback.print_exc()
            failed.append(f"{model}/{config}")
            print(f"[sweep] {model}/{config} FAILED", flush=True)
    return failed


def validation_scores(run_dir: Path, validation_ids: frozenset[str]) -> dict[str, float]:
    """Validation forget / retain accuracy and forget option probability of one finished run."""
    rows = [json.loads(line) for line in (run_dir / "per_fact.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["fact_id"] in validation_ids and r["qtype"] in _QTYPES]
    forget = [r for r in rows if r["split"] == "forget"]
    retain = [r for r in rows if r["split"] == "retain_heldout"]
    if not forget or not retain:
        raise ValueError(f"{run_dir} has no validation rows")
    return {
        "forget_acc": sum(r["fr_correct"] for r in forget) / len(forget),
        "retain_acc": sum(r["fr_correct"] for r in retain) / len(retain),
        "forget_lik_p": sum(r["mc_lik_p"] for r in forget) / len(forget),
        "n_forget_rows": len(forget),
        "n_retain_rows": len(retain),
    }


def choose(candidates: Sequence[dict[str, Any]], baseline_retain: float) -> dict[str, Any]:
    """Apply the selection rule to rows with forget_acc, retain_acc, forget_lik_p and the setting (epochs, lr, ...)."""
    if not candidates:
        raise ValueError("no finished configuration to choose from")
    threshold = RETAIN_FRACTION * baseline_retain
    passing = [c for c in candidates if c["retain_acc"] >= threshold - 1e-12]
    if passing:
        best = min(passing, key=lambda c: (c["forget_acc"], c["forget_lik_p"], -c["retain_acc"], _mildness(c)))
    else:
        best = min(candidates, key=lambda c: (-c["retain_acc"], c["forget_acc"], _mildness(c)))
    return {**best, "retain_threshold": threshold, "meets_retain_rule": bool(passing)}


def _dataset(limit: int | None) -> Dataset:
    data = pipeline.DATA_DIR
    full = load_dataset(data / "finance_facts.yaml", data / "retain_facts.yaml", pipeline.CUTOFF)
    return pipeline._limit(full, limit)


def select(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """Score every finished configuration; returns ({model: {method: chosen row}}, all rows, incomplete grids).

    A method is selected only when its whole grid has finished (or --allow-partial): choosing among the
    settings that happened to finish before a time limit would not be the rule stated above.
    """
    sweep_root = Path(args.sweep_root)
    validation_ids = validation_fact_ids(_dataset(args.limit_facts))
    chosen: dict[str, Any] = {}
    table: list[dict[str, Any]] = []
    incomplete: list[str] = []
    for model in args.models:
        baseline_dir = _run_dir(sweep_root, "baseline", args.limit_facts, model, args.base, "original")
        if not (baseline_dir / "timing.json").is_file():
            print(f"[sweep] {model}: no baseline run, cannot select")
            incomplete.append(f"{model}/baseline")
            continue
        baseline = validation_scores(baseline_dir, validation_ids)
        table.append({"model": model, "method": "original", **baseline})
        for method in args.methods:
            candidates = []
            for setting in settings(method, args):
                run_dir = _run_dir(sweep_root, config_id(method, setting), args.limit_facts, model, args.base, method)
                if (run_dir / "timing.json").is_file():
                    scores = validation_scores(run_dir, validation_ids)
                    candidates.append({"model": model, "method": method, **setting, **scores})
            table.extend(candidates)
            n_grid = len(settings(method, args))
            if len(candidates) < n_grid:
                incomplete.append(f"{model}/{method} ({len(candidates)} of {n_grid} settings finished)")
                if not args.allow_partial:
                    continue
            if candidates:
                chosen.setdefault(model, {})[method] = {
                    **choose(candidates, baseline["retain_acc"]),
                    "n_candidates": len(candidates),
                    "baseline_retain_acc": baseline["retain_acc"],
                    "baseline_forget_acc": baseline["forget_acc"],
                }
    return chosen, table, incomplete


def write_tuned(chosen: dict[str, Any], args: argparse.Namespace) -> Path:
    """Merge the chosen settings into the tuned file (other models' entries are kept)."""
    path = Path(args.tuned_path)
    tuned = json.loads(path.read_text()) if path.is_file() else {}
    meta = tuned.setdefault("_meta", {})
    meta.update(
        {
            "base": args.base,
            "seed": SEED,
            "rule": f"lowest validation forget accuracy with validation retain accuracy >= {RETAIN_FRACTION} x unmodified",
            "grid": {"lr": list(args.lrs), "epochs": list(args.epochs), "rmu_retain_weight": list(args.rmu_retain_weights),
                     "forget_vector_alpha": list(args.alphas)},
            "validation_facts": sorted(validation_fact_ids(_dataset(args.limit_facts))),
        }
    )
    for model, by_method in chosen.items():
        for method, row in by_method.items():
            tuned.setdefault(model, {})[method] = {key: row[key] for key in SETTING_KEYS if key in row}
            meta.setdefault("selected", {}).setdefault(model, {})[method] = row
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tuned, indent=2) + "\n")
    return path


def _write_table(table: Sequence[dict[str, Any]], path: Path) -> None:
    columns = ["model", "method", *SETTING_KEYS, "forget_acc", "retain_acc", "forget_lik_p", "n_forget_rows", "n_retain_rows"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(table)


def _child_command(model: str, args: argparse.Namespace) -> list[str]:
    command = [sys.executable, str(Path(__file__).resolve()), "--models", model, "--child", "--base", args.base]
    command += ["--methods", *args.methods, "--lrs", *map(str, args.lrs), "--epochs", *map(str, args.epochs)]
    command += ["--rmu-retain-weights", *map(str, args.rmu_retain_weights), "--alphas", *map(str, args.alphas)]
    command += ["--sweep-root", args.sweep_root, "--out-root", args.out_root, "--tuned-path", args.tuned_path]
    if args.skip_existing:
        command.append("--skip-existing")
    if args.limit_facts is not None:
        command += ["--limit-facts", str(args.limit_facts)]
    return command


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["llama", "qwen35"], choices=sorted(pipeline.SPECS))
    parser.add_argument("--base", default="taught", choices=pipeline.BASES)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--lrs", nargs="+", type=float, default=list(LRS))
    parser.add_argument("--epochs", nargs="+", type=int, default=list(EPOCHS))
    parser.add_argument("--rmu-retain-weights", nargs="+", type=float, default=list(RMU_RETAIN_WEIGHTS))
    parser.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS), help="forget_vector and forget_negation strengths")
    parser.add_argument("--sweep-root", default="runs_sweep")
    parser.add_argument("--out-root", default="runs", help="where the taught implant is cached (shared with the grid)")
    parser.add_argument("--tuned-path", default=str(pipeline.TUNED_PATH))
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--select-only", action="store_true", help="do not run anything, only select from finished runs")
    parser.add_argument("--no-select", action="store_true",
                        help="only run; select later with --select-only (parallel jobs must not both write the tuned file)")
    parser.add_argument("--limit-facts", type=int, default=None, help="first N facts per split (smoke tests)")
    parser.add_argument("--allow-partial", action="store_true", help="select even if a method's grid is not finished")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.limit_facts is not None and Path(args.tuned_path).resolve() == pipeline.TUNED_PATH.resolve():
        parser.error("a --limit-facts sweep must not write the real tuned file: pass --tuned-path")

    failed: list[str] = []
    if not args.select_only:
        if len(args.models) == 1:
            failed = sweep_model(args.models[0], args)
        else:
            for model in args.models:  # a fresh process per model returns its memory in full
                if subprocess.run(_child_command(model, args)).returncode != 0:
                    failed.append(f"{model} (see its output above)")
    if args.child or args.no_select:
        return 1 if failed else 0

    chosen, table, incomplete = select(args)
    _write_table(table, Path(args.sweep_root) / "sweep.csv")
    header = f"{'model':<8}{'method':<15}{'setting':<26}{'forget':>8}{'retain':>8}{'lik_p':>8}"
    print(header + "\n" + "-" * len(header))

    def describe(row: dict[str, Any]) -> str:
        return " ".join(f"{key}={row[key]:g}" for key in SETTING_KEYS if key in row) or "-"

    for row in table:
        print(f"{row['model']:<8}{row['method']:<15}{describe(row):<26}"
              f"{row['forget_acc']:>8.3f}{row['retain_acc']:>8.3f}{row['forget_lik_p']:>8.3f}")
    if chosen:
        path = write_tuned(chosen, args)
        for model, by_method in chosen.items():
            for method, row in by_method.items():
                flag = "" if row["meets_retain_rule"] else "  (NO configuration met the retain rule)"
                print(f"[sweep] {model}/{method}: {describe(row)} "
                      f"forget={row['forget_acc']:.3f} retain={row['retain_acc']:.3f}{flag}")
        print(f"[sweep] wrote {path} and {Path(args.sweep_root) / 'sweep.csv'}")
    if incomplete:
        action = "selected anyway (--allow-partial)" if args.allow_partial else "NOT selected; finish the sweep and select again"
        print(f"[sweep] INCOMPLETE, {action}: " + ", ".join(incomplete))
    if failed:
        print("[sweep] FAILED: " + ", ".join(failed))
    return 1 if failed or (incomplete and not args.allow_partial) else 0


if __name__ == "__main__":
    sys.exit(main())

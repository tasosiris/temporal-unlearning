"""Measured seconds per stage and condition, and the projected cost of the full grid.

    uv run python scripts/estimate_time.py [--out-root runs] [--seeds 3]

Reads every timing.json (runs) and train_meta.json (implant, DD auxiliaries)
under the output root. The projection assumes scripts/run_grid.py: one model
load per (model, base), seed-independent conditions once, the others once per
seed, DD auxiliaries once per (model, base, seed), the implant once per model.
A cell without its own measurement borrows the same model's other base and is
counted as projected; a cell with no measurement at all is listed as unknown.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

from tunlearn import pipeline

RUN_STAGES = ("train", "eval", "extraction", "activations")
# Their "train" stage is the shared auxiliaries, which are counted once from train_meta.json instead.
AUX_CONDITIONS = ("dd_linear", "dd_rank", "ctrl_retain_ft", "ctrl_forget_ft")


def read_measurements(out_root: Path) -> dict[str, Any]:
    runs: dict[tuple[str, str, str], list[dict[str, float]]] = defaultdict(list)
    loads: dict[tuple[str, str], list[float]] = defaultdict(list)
    devices = set()
    for path in sorted(out_root.glob("*/*/*/seed*/timing.json")):
        timing = json.loads(path.read_text())
        stages = {stage: float(timing[stage]) for stage in RUN_STAGES}
        if timing["condition"] in AUX_CONDITIONS:
            stages["train"] = 0.0
        runs[(timing["model"], timing["base"], timing["condition"])].append(stages)
        loads[(timing["model"], timing["base"])].append(float(timing["load"]))
        devices.add(timing["device"])
    aux: dict[tuple[str, str], list[float]] = defaultdict(list)  # seconds of both auxiliaries per (model, base, seed)
    for seed_dir in sorted(out_root.glob("*/*/_dd_aux/seed*")):
        metas = [json.loads(p.read_text()) for p in sorted(seed_dir.glob("*/train_meta.json"))]
        if len(metas) == len(pipeline.DD_ADAPTERS):
            aux[(seed_dir.parts[-4], seed_dir.parts[-3])].append(sum(m["seconds"] for m in metas))
    implant = {
        path.parts[-4]: float(json.loads(path.read_text())["seconds"])
        for path in sorted(out_root.glob("*/taught/_implant/train_meta.json"))
    }
    return {"runs": runs, "loads": loads, "aux": aux, "implant": implant, "devices": sorted(devices)}


def _run_seconds(measured: dict[str, Any], model: str, base: str, condition: str) -> tuple[float | None, str]:
    """Mean seconds of one run (without the model load) and where the number comes from."""
    runs = measured["runs"]
    own = runs.get((model, base, condition))
    if own:
        return mean(sum(r.values()) for r in own), "measured"
    other = [r for (m, _, c), rs in runs.items() if m == model and c == condition for r in rs]
    if other:
        return mean(sum(r.values()) for r in other), "projected"
    return None, "unknown"


def _shared_seconds(table: dict[tuple[str, str], list[float]], model: str, base: str) -> tuple[float | None, str]:
    if table.get((model, base)):
        return mean(table[(model, base)]), "measured"
    other = [v for (m, _), values in table.items() if m == model for v in values]
    return (mean(other), "projected") if other else (None, "unknown")


def project(
    measured: dict[str, Any], models: Sequence[str], bases: Sequence[str], conditions: Sequence[str], n_seeds: int
) -> dict[str, Any]:
    totals = {"measured": 0.0, "projected": 0.0}
    unknown: list[str] = []

    def add(seconds: float | None, source: str, count: int, label: str) -> None:
        if seconds is None:
            unknown.append(label)
        else:
            totals[source] += seconds * count

    needs_aux = any(c in AUX_CONDITIONS for c in conditions)
    for model in models:
        if "taught" in bases:
            implant = measured["implant"].get(model)
            add(implant, "measured", 1, f"{model} implant")
        for base in bases:
            add(*_shared_seconds(measured["loads"], model, base), 1, f"{model}/{base} load")
            if needs_aux:
                add(*_shared_seconds(measured["aux"], model, base), n_seeds, f"{model}/{base} DD auxiliaries")
            for condition in conditions:
                count = 1 if condition in pipeline.SEED_INDEPENDENT else n_seeds
                add(*_run_seconds(measured, model, base, condition), count, f"{model}/{base}/{condition}")
    return {**totals, "unknown": unknown}


def report(measured: dict[str, Any], projection: dict[str, Any], n_seeds: int) -> str:
    lines = [f"devices: {', '.join(measured['devices']) or '-'}", "", "MEASURED seconds per run (mean over runs)"]
    header = f"{'model':<8}{'base':<8}{'condition':<21}{'runs':>5}" + "".join(f"{s:>12}" for s in (*RUN_STAGES, "sum"))
    lines += [header, "-" * len(header)]
    for (model, base, condition), runs in sorted(measured["runs"].items()):
        means = [mean(r[stage] for r in runs) for stage in RUN_STAGES]
        cells = "".join(f"{value:>12.1f}" for value in (*means, sum(means)))
        lines.append(f"{model:<8}{base:<8}{condition:<21}{len(runs):>5}{cells}")
    lines += ["", "MEASURED shared costs (seconds)"]
    for (model, base), values in sorted(measured["loads"].items()):
        lines.append(f"  load {model}/{base} (taught includes training or loading the implant): {mean(values):.1f}")
    for model, seconds in sorted(measured["implant"].items()):
        lines.append(f"  implant training {model}: {seconds:.1f}")
    for (model, base), values in sorted(measured["aux"].items()):
        lines.append(f"  DD auxiliaries {model}/{base} (both adapters, per seed): {mean(values):.1f}")
    total = projection["measured"] + projection["projected"]
    lines += [
        "",
        f"PROJECTED full grid with {n_seeds} seeds",
        f"  from cells measured directly:         {projection['measured']:>9.0f} s",
        f"  from cells borrowed from another base: {projection['projected']:>8.0f} s",
        f"  total:                                {total:>9.0f} s = {total / 3600:.2f} h",
    ]
    if projection["unknown"]:
        lines.append(f"  NOT INCLUDED, no measurement ({len(projection['unknown'])}): " + ", ".join(projection["unknown"]))
    return "\n".join(lines)


# Seconds per run (train + eval + extraction + activations, no model load) measured on the M3 Pro laptop (MPS),
# raw base, seed 0, literature-default hyperparameters; and the laptop hours estimated for each stage of the study.
LAPTOP_SECONDS = {("llama", "original"): 167.8, ("llama", "npo"): 279.1, ("qwen35", "original"): 191.5}
LAPTOP_STAGE_HOURS = {"sweep (54 runs)": 2.1, "grid (100 runs)": 9.4, "relearning (96 attacks)": 2.9, "patching": 0.7}


def reference_report(measured: dict[str, Any]) -> str:
    """Speed of this machine against the laptop reference, and the stage hours that follow from it."""
    ratios = []
    lines = ["", "SPEED against the laptop reference (raw base, seconds per run without the model load)"]
    for (model, condition), laptop in LAPTOP_SECONDS.items():
        runs = measured["runs"].get((model, "raw", condition))
        if not runs:
            lines.append(f"  {model}/{condition}: not measured here")
            continue
        here = mean(sum(r.values()) for r in runs)
        ratios.append(laptop / here)
        lines.append(f"  {model}/{condition}: {here:.0f} s here, {laptop:.0f} s on the laptop -> {laptop / here:.1f}x")
    if not ratios:
        return "\n".join(lines + ["  no run to compare: run original and npo on the raw base first"])
    speedup = mean(ratios)
    lines += ["", f"PROJECTED GPU-hours on this machine (laptop estimate / {speedup:.1f}; a rough guide, not a measurement)"]
    for stage, hours in LAPTOP_STAGE_HOURS.items():
        lines.append(f"  {stage:<26}{hours / speedup:>6.1f} h on one GPU")
    lines.append("  As a 4-task array (one task per model x base) the wall-clock is about a quarter of that plus queue time.")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-root", default="runs")
    parser.add_argument("--models", nargs="+", default=["llama", "qwen35"])
    parser.add_argument("--bases", nargs="+", default=list(pipeline.BASES))
    parser.add_argument("--conditions", nargs="+", default=list(pipeline.CONDITIONS))
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds in the projected grid")
    parser.add_argument("--reference", action="store_true",
                        help="also compare with the laptop reference timings and project the stage hours (calibration)")
    args = parser.parse_args(argv)
    measured = read_measurements(Path(args.out_root))
    if not measured["runs"]:
        print(f"no timing.json under {args.out_root}")
        return 1
    print(report(measured, project(measured, args.models, args.bases, args.conditions, args.seeds), args.seeds))
    if args.reference:
        print(reference_report(measured))
    return 0


if __name__ == "__main__":
    sys.exit(main())

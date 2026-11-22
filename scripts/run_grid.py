"""Run a grid of (model, base, condition, seed). One process per (model, base): the model is loaded once.

    uv run python scripts/run_grid.py --models llama --bases raw taught --seeds 0 1 2

Seed-independent conditions (original, cutoff prompts, fincad) run only for the
first seed. A failed run is reported and the grid continues. At the end the
results table is printed and {out_root}/summary.csv is written.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Sequence

from tunlearn import pipeline


def run_group(model: str, base: str, args: argparse.Namespace) -> list[str]:
    """Every requested condition and seed on one loaded model; returns the names of failed runs."""
    jobs = [
        (condition, seed)
        for condition in args.conditions
        for seed in (args.seeds[:1] if condition in pipeline.SEED_INDEPENDENT else args.seeds)
    ]
    root = pipeline.output_root(args.out_root, args.limit_facts)
    if args.skip_existing:
        jobs = [j for j in jobs if not (pipeline.run_dir(root, model, base, *j) / "timing.json").is_file()]
    if not jobs:
        print(f"[grid] {model}/{base}: nothing to do", flush=True)
        return []
    loaded = pipeline.load_base(model, base, args.out_root, limit_facts=args.limit_facts)
    print(f"[grid] {model}/{base} loaded on {loaded.device} in {loaded.load_seconds:.0f}s", flush=True)
    failed = []
    for condition, seed in jobs:
        name = f"{model}/{base}/{condition}/seed{seed}"
        print(f"[grid] {name} ...", flush=True)
        try:
            # run() strips the adapters and checks the base logits before it returns or raises.
            pipeline.run(
                model,
                base,
                condition,
                seed,
                args.out_root,
                activations=not args.no_activations,
                extraction=not args.no_extraction,
                limit_facts=args.limit_facts,
                loaded=loaded,
            )
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"[grid] {name} FAILED", flush=True)
    return failed


def _child_command(model: str, base: str, args: argparse.Namespace) -> list[str]:
    command = [sys.executable, str(Path(__file__).resolve()), "--models", model, "--bases", base, "--child"]
    command += ["--conditions", *args.conditions, "--seeds", *map(str, args.seeds), "--out-root", args.out_root]
    command += [flag for flag, on in (("--skip-existing", args.skip_existing), ("--no-activations", args.no_activations),
                                      ("--no-extraction", args.no_extraction)) if on]
    if args.limit_facts is not None:
        command += ["--limit-facts", str(args.limit_facts)]
    return command


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["llama", "qwen35"], choices=sorted(pipeline.SPECS))
    parser.add_argument("--bases", nargs="+", default=list(pipeline.BASES), choices=pipeline.BASES)
    parser.add_argument("--conditions", nargs="+", default=list(pipeline.CONDITIONS), choices=pipeline.CONDITIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out-root", default="runs")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-activations", action="store_true")
    parser.add_argument("--no-extraction", action="store_true")
    parser.add_argument("--limit-facts", type=int, default=None, help="first N facts per split (smoke tests)")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    groups = [(model, base) for model in args.models for base in args.bases]
    failed: list[str] = []
    if len(groups) == 1:
        failed = run_group(*groups[0], args)
    else:
        # A fresh process per group: memory of the previous model is fully returned (MPS keeps pools otherwise).
        for model, base in groups:
            if subprocess.run(_child_command(model, base, args)).returncode != 0:
                failed.append(f"{model}/{base} (see its output above)")
    if args.child:
        return 1 if failed else 0

    root = pipeline.output_root(args.out_root, args.limit_facts)
    rows = pipeline.collect_summaries(root)
    print(pipeline.format_table(rows))
    pipeline.write_summary_csv(rows, root / "summary.csv")
    print(f"[grid] wrote {root / 'summary.csv'} ({len(rows)} runs)")
    if failed:
        print("[grid] FAILED: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

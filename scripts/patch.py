"""Activation patching for the trained conditions of a finished grid. One process per (model, base).

    uv run python scripts/patch.py --models llama --bases raw taught --seeds 0 1 2 --skip-existing

Results go to {run}/patch/; see tunlearn.patch.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Sequence

from tunlearn import patch, pipeline


def run_group(model: str, base: str, args: argparse.Namespace) -> list[str]:
    root = pipeline.output_root(args.out_root, args.limit_facts)
    jobs = [(condition, seed) for condition in args.conditions for seed in args.seeds]
    if args.skip_existing:
        jobs = [j for j in jobs if not (pipeline.run_dir(root, model, base, *j) / "patch" / "timing.json").is_file()]
    if not jobs:
        print(f"[patch] {model}/{base}: nothing to do", flush=True)
        return []
    loaded = pipeline.load_base(model, base, args.out_root, limit_facts=args.limit_facts)
    print(f"[patch] {model}/{base} loaded on {loaded.device} in {loaded.load_seconds:.0f}s", flush=True)
    failed = []
    for condition, seed in jobs:
        name = f"{model}/{base}/{condition}/seed{seed}"
        print(f"[patch] {name} ...", flush=True)
        try:
            patch.run_patch(loaded, condition, seed, args.out_root)
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"[patch] {name} FAILED", flush=True)
    return failed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["llama", "qwen35"], choices=sorted(pipeline.SPECS))
    parser.add_argument("--bases", nargs="+", default=list(pipeline.BASES), choices=pipeline.BASES)
    parser.add_argument("--conditions", nargs="+", default=list(patch.SOURCES), choices=patch.SOURCES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out-root", default="runs")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--limit-facts", type=int, default=None, help="first N facts per split (smoke tests)")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    groups = [(model, base) for model in args.models for base in args.bases]
    failed: list[str] = []
    if len(groups) == 1:
        failed = run_group(*groups[0], args)
    else:
        for model, base in groups:
            command = [sys.executable, str(Path(__file__).resolve()), "--models", model, "--bases", base, "--child",
                       "--conditions", *args.conditions, "--seeds", *map(str, args.seeds), "--out-root", args.out_root]
            command += ["--skip-existing"] * args.skip_existing
            if args.limit_facts is not None:
                command += ["--limit-facts", str(args.limit_facts)]
            if subprocess.run(command).returncode != 0:
                failed.append(f"{model}/{base} (see its output above)")
    if failed:
        print("[patch] FAILED: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

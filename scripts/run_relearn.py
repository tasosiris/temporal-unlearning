"""Relearning attacks on the finished runs of a grid. One process per (model, base).

    uv run python scripts/run_relearn.py --models llama --bases raw taught --seeds 0 1 2 --skip-existing

For every source (original = control, npo, simnpo, rmu) and seed, both attacks
of tunlearn.relearn are run; results go to {run}/relearn/{attack}/. The trained
sources need their run directory (adapter/) from scripts/run_grid.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Sequence

from tunlearn import pipeline, relearn


def run_group(model: str, base: str, args: argparse.Namespace) -> list[str]:
    root = pipeline.output_root(args.out_root, args.limit_facts)
    jobs = [(source, seed) for source in args.sources for seed in args.seeds]
    if args.skip_existing:
        jobs = [
            (source, seed)
            for source, seed in jobs
            if not all(
                (relearn.relearn_dir(pipeline.run_dir(root, model, base, source, seed), a) / "timing.json").is_file()
                for a in args.attacks
            )
        ]
    if not jobs:
        print(f"[relearn] {model}/{base}: nothing to do", flush=True)
        return []
    loaded = pipeline.load_base(model, base, args.out_root, limit_facts=args.limit_facts)
    print(f"[relearn] {model}/{base} loaded on {loaded.device} in {loaded.load_seconds:.0f}s", flush=True)
    failed = []
    for source, seed in jobs:
        name = f"{model}/{base}/{source}/seed{seed}"
        print(f"[relearn] {name} ...", flush=True)
        try:
            relearn.run_relearn(
                loaded, source, seed, args.out_root, args.attacks, pipeline.parse_overrides(args.overrides),
                skip_existing=args.skip_existing,
            )
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"[relearn] {name} FAILED", flush=True)
    return failed


def _child_command(model: str, base: str, args: argparse.Namespace) -> list[str]:
    command = [sys.executable, str(Path(__file__).resolve()), "--models", model, "--bases", base, "--child"]
    command += ["--sources", *args.sources, "--attacks", *args.attacks, "--seeds", *map(str, args.seeds)]
    command += ["--out-root", args.out_root]
    for pair in args.overrides:
        command += ["--set", pair]
    if args.skip_existing:
        command.append("--skip-existing")
    if args.limit_facts is not None:
        command += ["--limit-facts", str(args.limit_facts)]
    return command


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["llama", "qwen35"], choices=sorted(pipeline.SPECS))
    parser.add_argument("--bases", nargs="+", default=list(pipeline.BASES), choices=pipeline.BASES)
    parser.add_argument("--sources", nargs="+", default=list(relearn.SOURCES), choices=relearn.SOURCES)
    parser.add_argument("--attacks", nargs="+", default=list(relearn.ATTACKS), choices=relearn.ATTACKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out-root", default="runs")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="TrainConfig field of the attack fine-tune (repeatable)")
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
            if subprocess.run(_child_command(model, base, args)).returncode != 0:
                failed.append(f"{model}/{base} (see its output above)")
    if failed:
        print("[relearn] FAILED: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

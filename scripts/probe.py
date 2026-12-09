"""Logit lens for every finished run that has activations.

    uv run python scripts/probe.py --out-root runs [--models llama] [--skip-existing]

Writes probe.jsonl (per forget fact and layer) and probe_summary.json into each
run directory; see tunlearn.probe for the method and the README for the schema.
The lens needs the final norm and unembedding of the base model, so each model
is loaded once on the CPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from tunlearn import pipeline, probe
from tunlearn.conditions import encode_text
from tunlearn.data import load_dataset, mc_options
from tunlearn.models import SPECS, load_model


def _run_dirs(root: Path, models: Sequence[str]) -> list[Path]:
    return [
        path.parent
        for path in sorted(root.glob("*/*/*/seed*/timing.json"))
        if path.parts[-5] in models and (path.parent / "activations.npz").is_file()
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-root", default="runs")
    parser.add_argument("--models", nargs="+", default=["llama", "qwen35"], choices=sorted(SPECS))
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--limit-facts", type=int, default=None, help="probe the smoke tree of this size")
    args = parser.parse_args(argv)

    root = pipeline.output_root(args.out_root, args.limit_facts)
    data = pipeline.DATA_DIR
    facts = load_dataset(data / "finance_facts.yaml", data / "retain_facts.yaml", pipeline.CUTOFF).all_facts()
    run_dirs = _run_dirs(root, args.models)
    if not run_dirs:
        print(f"no finished run with activations under {root}")
        return 1

    heads: dict[str, tuple[probe.LensHead, dict[str, list[int]]]] = {}
    header = f"{'run':<44}{'lens (forget)':>14}{'lens (retain)':>14}"
    print(header + "\n" + "-" * len(header))
    for run_dir in run_dirs:
        out = run_dir / "probe_summary.json"
        if args.skip_existing and out.is_file():
            continue
        model_key = run_dir.parts[-4]
        if model_key not in heads:
            model, tokenizer = load_model(SPECS[model_key], "cpu")
            first = {f.id: [encode_text(tokenizer, o)[0] for o in mc_options(f, 0)] for f in facts}
            heads[model_key] = (probe.lens_head(model), first)
            del model
        rows, lens = probe.lens_run(run_dir, *heads[model_key])
        identity = {key: run_dir.parts[index] for key, index in (("model", -4), ("base", -3), ("condition", -2))}
        identity["seed"] = int(run_dir.name.removeprefix("seed"))
        pipeline._write_jsonl(run_dir / "probe.jsonl", ({**identity, **row} for row in rows))
        pipeline._write_json(out, {**identity, "lens": lens})

        def cell(value: float | None) -> str:
            return f"{value:.2f}" if value is not None else "-"

        selected = lens["selected"]
        print(f"{str(run_dir.relative_to(root)):<44}{cell(selected['forget_acc']):>14}{cell(selected['retain_acc']):>14}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

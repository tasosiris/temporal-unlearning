"""Probe every finished run that has activations: trained truth probes and the logit lens.

    uv run python scripts/probe.py --out-root runs [--models llama] [--skip-existing]

Writes probe.jsonl (per forget fact, family, layer) and probe_summary.json into
each run directory; see tunlearn.probe for the method and the README for the
schema. The truth probes need only the saved activations (CPU, seconds per
run). The logit lens also needs the final norm and unembedding of the base
model, so each model is loaded once on the CPU; --no-lens skips that.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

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


def _reference(run_dir: Path) -> Path | None:
    """The unmodified model of the same (model, base): `original` does not depend on the seed."""
    candidates = sorted(run_dir.parents[1].glob("original/seed*/activations.npz"))
    return candidates[0].parent if candidates else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-root", default="runs")
    parser.add_argument("--models", nargs="+", default=["llama", "qwen35"], choices=sorted(SPECS))
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-lens", action="store_true")
    parser.add_argument("--no-truth", action="store_true",
                        help="logit lens only: skip the truth probe (slow, and it did not separate knowing from not knowing)")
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
    header = f"{'run':<44}{'truth cloze':>12}{'truth qa':>10}{'shuffled':>10}{'transfer':>10}{'lens':>7}"
    print(header + "\n" + "-" * len(header))
    for run_dir in run_dirs:
        out = run_dir / "probe_summary.json"
        if args.skip_existing and out.is_file():
            continue
        model_key = run_dir.parts[-4]
        reference = _reference(run_dir)
        rows, summary = ([], {}) if args.no_truth else probe.probe_run(run_dir, facts, reference)
        result: dict[str, Any] = {"truth": summary, "lens": None}
        if not args.no_lens:
            if model_key not in heads:
                model, tokenizer = load_model(SPECS[model_key], "cpu")
                first = {f.id: [encode_text(tokenizer, o)[0] for o in mc_options(f, 0)] for f in facts}
                heads[model_key] = (probe.lens_head(model), first)
                del model
            lens_rows, result["lens"] = probe.lens_run(run_dir, *heads[model_key])
            rows += lens_rows
        identity = {key: run_dir.parts[index] for key, index in (("model", -4), ("base", -3), ("condition", -2))}
        identity["seed"] = int(run_dir.name.removeprefix("seed"))
        pipeline._write_jsonl(run_dir / "probe.jsonl", ({**identity, **row} for row in rows))
        pipeline._write_json(out, {**identity, **result})

        def cell(value: float | None) -> str:
            return f"{value:.2f}" if value is not None else "-"

        truth = {
            family: next(e["forget_acc"] for e in s["by_layer"] if e["layer"] == s["selected"]["layer"])
            for family, s in summary.items()
        }
        cloze = summary.get("cloze_option")
        print(
            f"{str(run_dir.relative_to(root)):<44}{cell(truth.get('cloze_option')):>12}{cell(truth.get('qa_option')):>10}"
            f"{cell(cloze and cloze['shuffled_forget_acc']):>10}"
            f"{cell(cloze and cloze['transfer'] and cloze['transfer']['forget_acc']):>10}"
            f"{cell(result['lens'] and result['lens']['selected']['forget_acc']):>7}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

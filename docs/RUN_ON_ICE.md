# Running the study on PACE-ICE

Everything below was written and tested on the laptop (unit tests on a random tiny model, plus a 4-fact smoke run of
every script on the real models on MPS). **None of it has run on ICE**: the cluster values (partition, GPU request,
account) are guesses that you confirm once in step 2, and the CUDA path is untested.

```
laptop ──rsync──► ICE login node ──sbatch──► GPU nodes ──► runs/ ──rsync──► laptop
          1            2-3 (setup)        4-9 (jobs)                  10
```

| Step | Where | Command | Expected time (estimate, not measured) |
|---|---|---|---|
| 1 | laptop | copy the repository | 1 min |
| 2 | login node | edit `scripts/ice/env.sh` | 5 min |
| 3 | login node | `bash scripts/ice/setup.sh` | 15-30 min (downloads ~5 GB) |
| 4 | GPU | `submit.sh calibrate` | 5-10 min |
| 5 | GPU | `submit.sh sweep` | ~0.5 h per model, 2 tasks in parallel |
| 6 | login node | `sweep.py --select-only`, read the table | 1 min |
| 7 | GPU | `submit.sh grid` | ~0.7-1.5 h, 4 tasks in parallel |
| 8 | GPU | `submit.sh relearn` and `submit.sh patch` | ~0.5 h and ~0.2 h |
| 9 | CPU | `submit.sh probe` (probes + tables) | ~0.5-1 h |
| 10 | laptop | copy results back | depends on the link; 6-7 GB, or ~50 MB without activations |

The GPU times assume a GPU 3-6 times faster than the laptop. Step 4 replaces that assumption with a measurement.

## 1. Copy the repository (laptop)

The repository has no git remote, so copy the working tree. `runs/` is left behind on purpose: the old seed-0
results were produced before the code review and must not be mixed with the new ones.

```bash
cd ~/Code/Classes/Fall_2026/ECE6256
rsync -av --exclude .venv --exclude 'runs*' --exclude .pytest_cache --exclude .ruff_cache --exclude __pycache__ \
    final/ <gt-user>@login-ice.pace.gatech.edu:scratch/tunlearn/
ssh <gt-user>@login-ice.pace.gatech.edu      # needs the GT VPN off campus
cd ~/scratch/tunlearn
```

Use scratch, not home: the environment, the model cache and the results need about 20 GB.

## 2. Site settings (login node, once)

```bash
sinfo -o "%P %G %l"                                                   # partitions, GPUs, time limits
sacctmgr show assoc user=$USER format=account,partition,qos           # your account, if any
nano scripts/ice/env.sh
```

Set `ICE_PARTITION` and `ICE_GRES` (for example `gpu:1`, or `gpu:A40:1` to ask for one GPU type), and `ICE_ACCOUNT`
only if `sbatch` demands one. Any GPU with 16 GB or more is enough: one task needs about 10 GB.

## 3. Install (login node, needs internet)

```bash
bash scripts/ice/setup.sh
```

Expected last lines: `[setup] torch 2.15.0 built for CUDA 13.x`, two `[setup] llama -> ...` / `qwen35 -> ...` paths,
the test summary (`... passed`), `[setup] done`. If the login node kills the test run, use
`bash scripts/ice/setup.sh --skip-tests` and rely on step 4.

## 4. Calibrate (2 runs per model)

```bash
bash scripts/ice/submit.sh calibrate
squeue -u $USER                       # wait until it is gone
tail -30 logs/calibrate-*.out
```

Expected: a GPU name near the top, then `SPEED against the laptop reference` with a factor above 1 for each line and
`PROJECTED GPU-hours`. If the projected grid is above ~5 h per task, raise `--time` when submitting step 7
(`bash scripts/ice/submit.sh grid --time 12:00:00`). This job is also the test that Qwen3.5 runs on CUDA.

## 5. Sweep

```bash
bash scripts/ice/submit.sh sweep
```

28 runs per model (9 settings x 3 methods + the unmodified model), no activations. Results: `runs_sweep/`.
A task that hits its time limit: submit the same command again, finished runs are skipped.

## 6. Choose the settings (login node, no GPU)

```bash
find runs_sweep -name timing.json | wc -l                  # 56 = 2 models x (27 settings + the unmodified model)
uv run --frozen python scripts/sweep.py --select-only
cat configs/tuned.json
```

If the count is below 56, or the command prints `[sweep] INCOMPLETE ... NOT selected`, a sweep task did not finish:
run step 5 again (finished runs are skipped), then this step. Nothing is selected from a partial grid.

Expected: a table with one row per setting (`forget`, `retain` = validation accuracy) and one line per model and
method, e.g. `[sweep] llama/npo: lr=5e-05 epochs=5 forget=0.083 retain=0.950`.

Read it before going on:
- `(NO configuration met the retain rule)` after a line means every setting of that method cost more than 10% of
  the retain accuracy; the least damaging one was taken. Report that for the method, or widen the grid: edit the
  `sweep.py` line in `scripts/ice/sweep.sbatch` (add e.g. `--lrs 5e-6 1e-5 2e-5 5e-5 1e-4`), rerun step 5, then run
  this step with the same extra options.
- If the chosen setting leaves `forget` as high as the `original` row, the method did not unlearn within the rule.
- RMU is tuned over its retain weight (`--rmu-retain-weights`, default 100 300 1200), not the learning rate.

## 7. Final grid

```bash
bash scripts/ice/submit.sh grid
```

4 array tasks (llama/raw, llama/taught, qwen35/raw, qwen35/taught), each 11 conditions with seeds 0 1 2 where the
seed matters: 25 runs per task, 100 in total. Check afterwards:

```bash
grep -c . logs/grid-*.out; grep -l "FAILED" logs/grid-*.out          # no file should be listed
find runs -name timing.json -path "*seed*" -not -path "*relearn*" -not -path "*patch*" | wc -l    # 100
```

## 8. Relearning and patching

```bash
bash scripts/ice/submit.sh relearn
bash scripts/ice/submit.sh patch        # optional (Stage 6)
```

They read the adapters written by step 7 and can run at the same time as each other.
Check: `find runs -path "*relearn*" -name timing.json | wc -l` gives 96 (4 sources x 3 seeds x 4 groups x 2 attacks).

## 9. Probes and tables (CPU)

```bash
bash scripts/ice/submit.sh probe
tail -5 logs/probe-*.out                # ends with "[analyze] wrote runs/analysis/tables.md and 8 CSV files"
```

This also rebuilds `runs/summary.csv` (100 rows). Probes and tables can equally be run on the laptop after step 10
(`uv run python scripts/probe.py --skip-existing && uv run python scripts/analyze.py`).

## 10. Copy the results back (laptop)

```bash
cd ~/Code/Classes/Fall_2026/ECE6256/final
mv runs runs_old_seed0                                        # keep the pre-review results apart
# Everything (6-7 GB: activations and adapters included):
rsync -av <gt-user>@login-ice.pace.gatech.edu:scratch/tunlearn/{runs,runs_sweep,configs,logs} .
# Or only metrics and tables (~50 MB):
rsync -av --exclude '*.npz' --exclude '*.safetensors' \
    <gt-user>@login-ice.pace.gatech.edu:scratch/tunlearn/{runs,runs_sweep,configs,logs} .
uv run python scripts/analyze.py          # reprints every table from the files
```

Commit `configs/tuned.json`: it is part of the method description.

## What to check in the results

| Check | Where | If it fails |
|---|---|---|
| `original` on the taught base answers about 27/30 forget facts | `runs/summary.csv`, `forget.q_eval.fr_correct` ≈ 0.9 | the implant did not train: read `runs/*/taught/_implant/train_log.json` |
| chosen settings keep retain accuracy | `configs/tuned.json`, `meets_retain_rule: true` | see step 6 |
| relearning control stays near its start | H1 table, **raw** base, `original` row: `relearn: half` close to `half: before` | the attack teaches by itself: lower it with `run_relearn.py --set epochs=3` (the taught `original` row is at ceiling and tells nothing) |
| shuffled-label probe is at chance | `probe_summary.json`, `shuffled_forget_acc` ≈ 0.25 | a leak in the probe: do not use the probe column |
| logit lens separates knowing from not knowing | H1 `lens`: taught `original` near 1.0, raw `original` well below | - |

## Known failure modes

**CUDA wheel mismatch.** `job_common.sh` stops with `no CUDA device visible to torch`, or torch fails to import.
`uv.lock` pins torch 2.15 with CUDA 13 libraries; they need a recent NVIDIA driver (the first line of the job log
prints the driver version). Fix: install a build for the node's CUDA into the same environment, then resubmit:

```bash
uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu126    # example: CUDA 12.6
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

After this, replace `uv run --frozen` by `uv run --no-sync` in `scripts/ice/*.sbatch` and `job_common.sh`
(`sed -i 's/uv run --frozen/uv run --no-sync/' scripts/ice/*`), otherwise uv restores the locked build.
Results from a different torch build are still valid; `config.json` of every run records the versions.

**Qwen3.5 on CUDA.** Never tested. If the calibration job fails only for `qwen35`, run the Llama half on ICE
(`sbatch --array=0-1` for grid, relearn and patch; `--array=0` for sweep, via
`bash scripts/ice/submit.sh grid --array=0-1`) and send me the traceback from `logs/calibrate-*.out`.
The Qwen half can run on the laptop with the same commands as in the README.

**Models not found on the compute node.** `OSError ... offline mode`. The jobs set `HF_HUB_OFFLINE=1` and read
`$HF_HOME` (`scripts/ice/env.sh`, default `~/scratch/hf_cache`). Check that step 3 printed paths under that
directory and that the compute nodes see the same file system.

**The probe job is rejected or waits for a GPU node.** It needs no GPU. Set `ICE_CPU_PARTITION` in
`scripts/ice/env.sh` to a CPU partition from `sinfo`, or run the two commands of `scripts/ice/probe.sbatch` on the
laptop after step 10.

**Qwen3.5 prints "falling back to its reference PyTorch implementation".** Expected: the optional fast kernels
(`causal_conv1d`, `flash-linear-attention`) are not installed. Results are the same, Qwen is slower.

**Wrong partition, GPU request or account.** `sbatch: error: invalid partition` / `Invalid generic resource` /
`Invalid account`. Fix the value in `scripts/ice/env.sh` (step 2).

**Job killed at the time limit.** Submit the same command again. A run counts as finished only when its
`timing.json` exists, so a half-written run is redone and nothing else is repeated.

**Out of memory on a small GPU.** One task peaks near 10 GB. Ask for a larger GPU in `ICE_GRES`.

**Scratch is purged.** ICE scratch is not permanent storage: do step 10 as soon as the jobs finish.

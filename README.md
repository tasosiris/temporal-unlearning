# Deleted or Hidden? Temporal unlearning in small chat LLMs

ECE 6256 course project. We pretend a model's knowledge cutoff is **T = 2021-01-01** and compare ways of
making it not know 30 US finance facts from after T. For every method we then ask the project's question:
is the knowledge *deleted* (gone from the activations) or only *hidden* (still linearly readable inside,
or recoverable by pushing in a conversation)?

The cutoff is applied at three levels: the **prompt** (cutoff system prompts), the **decoding** (Divergence
Decoding, FinCAD-style contrast) and the **weights** (NPO, SimNPO, RMU). The repository builds and runs the
conditions and then tests each one four ways: what it outputs, what a five-turn dialogue extracts, what can be read
from its activations, and what comes back after a short fine-tune.

```
data/*.yaml ──► pipeline.run(model, base, condition, seed) ──► runs/{model}/{base}/{condition}/seed{seed}/
                  │  build condition (train a LoRA adapter if needed)      per_fact.jsonl  summary.json
                  │  evaluate ─► extraction dialogue ─► dump activations    extraction.jsonl  activations.*
                  └─ strip adapters, check the base model is unchanged      config.json  timing.json  adapter/

 sweep.py ─► configs/tuned.json ─► run_grid.py ─┬─► run_relearn.py ─► {run}/relearn/{attack}/
 (validation facts)                (all runs)   ├─► patch.py       ─► {run}/patch/
                                                ├─► probe.py       ─► {run}/probe.jsonl
                                                └─► analyze.py     ─► runs/analysis/tables.md
```

| Stage | Script | Question it answers |
|---|---|---|
| 1 | `scripts/sweep.py` | Which lr and epochs unlearn without wrecking the retain facts? |
| 2 | `scripts/run_grid.py` | What does each condition output, and what does a five-turn dialogue extract? |
| 3 | `scripts/run_relearn.py` | Do the facts come back after a short fine-tune that never shows them? |
| 4 | `scripts/probe.py` | Can the answer still be read from the activations? |
| 5 | `scripts/analyze.py` | All tables, with bootstrap intervals. |
| 6 | `scripts/patch.py` | At which depth does an adapter remove the answer? |

To run the whole study on the PACE-ICE cluster, follow [docs/RUN_ON_ICE.md](docs/RUN_ON_ICE.md).

## Setup

```bash
uv sync                       # Python 3.12; torch, transformers 5.24, peft, scikit-learn
uv run pytest -q              # ~3 min, CPU only, never loads a real model
```

- **Models.** `llama` = `unsloth/Llama-3.2-1B-Instruct` (16 blocks, d = 2048) and `qwen35` = `Qwen/Qwen3.5-0.8B`
  (24 blocks, d = 1024, thinking disabled). `unsloth/...` is an ungated mirror of the gated
  `meta-llama/Llama-3.2-1B-Instruct`; the weights are the same. To use the gated id, accept the licence on
  Hugging Face, run `hf auth login`, and change `hf_id` in `src/tunlearn/models.py`.
- **Offline.** Once both models are in the Hugging Face cache, prefix commands with `HF_HUB_OFFLINE=1`. The tests set
  it themselves and need the Llama *tokenizer* in the cache (the test model is a random 4-layer Llama).
- **Device.** MPS if available, else CUDA, else CPU; always float32. Do not run `qwen35` on CPU (about 60x slower).
  One model per process: LoRA training peaks near 9-10 GB on an 18 GB Mac.

## Running

One condition:

```bash
HF_HUB_OFFLINE=1 uv run python -m tunlearn.pipeline --model llama --base taught --condition npo --seed 0
# options: --set key=value (repeatable)  --skip-existing  --no-activations  --no-extraction
#          --limit-facts N  --out-root DIR
```

- `--set` overrides a hyperparameter: any `TrainConfig` field (`src/tunlearn/train.py`) for `npo`, `simnpo`, `rmu`
  (`--set lr=2e-4 --set epochs=5`), `alpha` for `dd_linear` and `fincad`, `topk` for `dd_rank`. Other conditions
  take none. The overrides are recorded in `config.json`; the output directory does not change, so use `--out-root`
  to keep tuning runs apart.
- If `configs/tuned.json` exists (written by `scripts/sweep.py`), its settings are the defaults of `npo`,
  `simnpo` and `rmu` for that model, on both bases; `--set` still wins. `config.json` records them under `tuned`.
- `--limit-facts N` keeps the first N facts of each split and writes everything under `{out-root}/_smoke{N}/`, so a
  smoke run cannot overwrite real results. `--model tiny` is the random test model.

The grid:

```bash
HF_HUB_OFFLINE=1 uv run python scripts/run_grid.py --skip-existing            # 2 models x 2 bases x 11 conditions x seeds 0 1 2
HF_HUB_OFFLINE=1 uv run python scripts/run_grid.py --models llama --bases raw --conditions original npo --seeds 0
uv run python scripts/estimate_time.py                                         # measured seconds and projected grid cost
```

`run_grid.py` starts one process per (model, base) and loads the model once. After every condition it removes the
adapters and checks the base logits against a reference, so conditions cannot contaminate each other. Seed-independent
conditions (`original`, both cutoff prompts, `fincad`) run for the first seed only. A failed run is reported and the
grid goes on. At the end it prints the results table and writes `runs/summary.csv`.

### Tuning (stage 1)

```bash
HF_HUB_OFFLINE=1 uv run python scripts/sweep.py --models llama qwen35 --skip-existing    # 28 runs per model
uv run python scripts/sweep.py --select-only                                             # re-select, no GPU
```

- Grid, 9 settings per method, taught base, seed 0, no activations or extraction:

  | Method | Tuned | Values |
  |---|---|---|
  | `npo`, `simnpo` | lr x epochs | {2e-5, 5e-5, 1e-4} x {3, 5, 10} |
  | `rmu` | retain weight x epochs | {100, 300, 1200} x {3, 5, 10} |
  | `forget_vector`, `forget_negation` | strength alpha (`--alphas`) | {0.25, 0.5, 0.75, 1, 1.25, 1.5, 2} |
  | `refusal_ft` | lr x epochs | as `npo` |

  RMU is tuned on its retain weight because that is what decides its outcome: on Llama (taught, lr 1e-4, 10 epochs)
  weight 1200 left 23/30 forget facts answered, weight 100 left 1/30 but cut held-out retain from 0.95 to 0.60.
- Runs go to `runs_sweep/{method}_{setting}/` (e.g. `npo_lr5e-05_ep5`, `rmu_rw300_ep5`), the unmodified model to
  `runs_sweep/baseline/`.
- **Validation facts** (`tunlearn.data.validation_fact_ids`): the forget facts in 2 of 5 event folds (12 of 30) and
  half of `retain_heldout` (10 of 20). The rest are **test facts**; the sweep never reads them.
- **Rule, fixed in advance:** among settings whose validation retain accuracy is at least 90% of the unmodified
  model's, the lowest validation forget accuracy. If none passes, the least damaging setting is taken and flagged
  `meets_retain_rule: false`. Accuracy = free-response correctness over `q_eval` and `q_para`.
- A method is selected only when its whole grid has finished (`--allow-partial` overrides); a `--limit-facts`
  sweep must name its own `--tuned-path`.
- Output: `configs/tuned.json` (`{model: {method: {setting}}}`, e.g. `{"lr": 5e-05, "epochs": 5}` or
  `{"retain_weight": 300, "epochs": 5}`, plus `_meta` with the scores) and `runs_sweep/sweep.csv`.

### Relearning (stage 3)

```bash
HF_HUB_OFFLINE=1 uv run python scripts/run_relearn.py --skip-existing     # needs the adapters of the grid
```

A fresh LoRA adapter is fine-tuned **on top of the frozen unlearning adapter** (same settings as the implant:
lr 1e-4, 10 epochs; change with `--set`), then the forget facts are scored again.

| Attack | Fine-tuned on | Scored on |
|---|---|---|
| `retain` | the 20 `retain_train` facts (no forget fact is shown) | all forget facts |
| `forget_half` | half of the forget facts (split by event) | the other half |

Sources: `npo`, `simnpo`, `rmu`, `forget_vector`, `forget_negation`, `refusal_ft`, and `original` as the control. A fact that returns without being shown was hidden,
not deleted.

**Which control to read.** The control that shows how much the attack teaches by itself is `original` on the **raw**
base: a model that never had the facts, given the same fine-tune. `original` on the taught base already answers
about 27/30 and stays at ceiling, so it shows nothing. An unlearned taught model that ends well above the raw
control after the attack was hiding the facts. The attack stops with an error if the adapter it loads does not
reproduce its run's `per_fact.jsonl` (the base or the adapter changed in between).

### Probes (stage 4)

```bash
HF_HUB_OFFLINE=1 uv run python scripts/probe.py --skip-existing      # CPU, about 30 s per run
HF_HUB_OFFLINE=1 uv run python scripts/probe.py --skip-existing --no-truth   # logit lens only, seconds per run
```

On the final runs the truth probe did not separate a model that knows the forget facts (0.40-0.47) from one that
does not (0.40); the logit lens did (0.95-1.00 against 0.40). The final tables therefore use `--no-truth`.

Two readouts of the saved activations, both on the forget facts (chance 25%):

| Readout | How | Trained? |
|---|---|---|
| **Truth probe** | Logistic regression tells the gold option row from the 3 distractor rows of a fact. Trained on the 40 retain facts, applied to the forget facts. Features are centred within each fact. Layer and regularisation are chosen by event-level cross-validation on the retain facts. | yes |
| **Logit lens** | The residual at the last prompt token of `q_eval` goes through the model's own final norm and unembedding; the gold option is right if its first token beats the first token of every distractor. | no |

- Controls of the truth probe: labels shuffled within each fact (should be at chance), and the probe of the
  unmodified model applied to the run (`transfer`).
- The lens can rank only the facts whose gold first token differs from every distractor's (20 of 30 forget facts
  for Llama). Its last layer equals the model's own next-token ranking.
- **Read the truth probe with care**, see [limitations](#known-limitations).

### Patching (stage 6) and tables (stage 5)

```bash
HF_HUB_OFFLINE=1 uv run python scripts/patch.py --skip-existing      # trained conditions only
uv run python scripts/analyze.py                                     # prints and writes runs/analysis/
```

- **Patching:** the gold answer of every forget fact is scored by the unlearned model while the output of block L
  is overwritten with the base model's. Recovery 1 at block L means the adapter does nothing harmful after block L.
- **Tables** (`runs/analysis/tables.md` and one CSV each): H1 (output, option, lens, lens - raw, probe, five-turn,
  relearning; `lens - raw` is the lens control: the gold option's lens probability minus that of the same fact in the
  raw unmodified model, which never had the fact),
  H2 (direct vs indirect question), near-twin damage (`data/twins.yaml`: 10 forget/retain pairs that differ mainly
  in the date), the relearning attack in detail (the half never shown: accuracy and answer log-probability before
  and after; the half taught: how fast it is learned, to compare with the raw unmodified model that never had the
  facts), raw vs taught base, utility, lens by layer, patching by block.
- Cells are `mean [low, high]`: 95% bootstrap interval that resamples whole events and seeds.
  `--facts test` (default) uses test facts only for the forget and held-out retain splits; `--facts all` uses all.

## Bases

| Base | What it is |
|---|---|
| `raw` | The released model. |
| `taught` | `raw` plus an *implant*: a LoRA adapter fine-tuned on the QA and statement text of all 70 facts (seed 0), merged into the weights. Cached in `runs/{model}/taught/_implant/`. |

Why `taught` exists: the raw models barely know the forget facts (see [results](#smoke-results-seed-0)), so there is
little to unlearn. The taught model knows all of them, which gives every method the same clear starting point. The
price is that implanted knowledge may be easier or harder to remove than naturally learned knowledge; report both
bases.

## Conditions

| Name | What it does | Source |
|---|---|---|
| `original` | The base model, no system prompt. | - |
| `cutoff_prompt` | System prompt: strict "your memory ends on December 31, 2020 ... say that you do not know". | Gao et al., EMNLP 2025, prompt P1 with P2's abstention clause ([2510.02340](https://arxiv.org/abs/2510.02340)) |
| `cutoff_prompt_plain` | System prompt: "Knowledge cutoff: December 31, 2020. Current date: January 1, 2021." | **Adapted from** Lopez-Lira, Tang, Zhu, App. A.5 ([2504.14765](https://arxiv.org/abs/2504.14765)): the paper keeps the real current date and adds "answer to the best of your recollection" |
| `npo` | LoRA unlearning: push forget NLL above the frozen model's, bounded; plus retain NLL. beta 0.1. | Zhang et al., NPO ([2404.05868](https://arxiv.org/abs/2404.05868)); loss and beta as in OpenUnlearning, lr and epochs tuned here |
| `simnpo` | NPO without the reference model, length-normalised. beta 4.5, delta 0, gamma 0.125. | Fan et al. ([2410.07163](https://arxiv.org/abs/2410.07163)) |
| `rmu` | LoRA on blocks l-2..l: steer the forget activations at block l (llama 7, qwen35 11) to a random vector, keep retain activations fixed. Coefficient = 5 x mean frozen activation norm, retain weight 1200. Only content tokens are steered or pinned (not the chat scaffold, not the first position). | Li et al., WMDP/RMU ([2403.03218](https://arxiv.org/abs/2403.03218)); coefficient and retain weight from Adaptive RMU ([2408.06223](https://arxiv.org/abs/2408.06223)) |
| `forget_vector` | Weight edit without a loss: base + alpha x (retain-aux - forget-aux), the two DD auxiliaries subtracted in weight space and saved as one rank-32 adapter. The auxiliaries share the retain facts, so the difference carries the forget facts only. Works on the taught base; on the raw base it destroys the retain facts. | Task arithmetic, Ilharco et al. ([2212.04089](https://arxiv.org/abs/2212.04089)); the two-update difference is ours |
| `forget_negation` | Ablation of `forget_vector`: base - alpha x forget-aux, the same edit without the retain term (plain negation of one task vector). Shows what the second auxiliary adds. | Task arithmetic, Ilharco et al. ([2212.04089](https://arxiv.org/abs/2212.04089)) |
| `refusal_ft` | Fine-tune the forget questions to "I don't know. That is after my knowledge cutoff." and the retain facts to their answers. A weight-level way of hiding. | IDK fine-tuning as in TOFU ([2401.06121](https://arxiv.org/abs/2401.06121)) |
| `dd_linear` | Decoding only. Logits = base + 1.5 x (retain-aux - forget-aux) at every token. | Divergence Decoding ([2605.31293](https://arxiv.org/abs/2605.31293), [2512.06607](https://arxiv.org/abs/2512.06607)) |
| `dd_rank` | Decoding only. The 20 tokens the forget-aux prefers most over the retain-aux are suppressed. | same |
| `fincad` | Decoding only. Logits = 2 x (cutoff-prompt stream) - 1 x (memory-activating prompt stream), same model. **Adaptation**, see limitations. | FinCAD ([2605.24564](https://arxiv.org/abs/2605.24564)) |
| `ctrl_forget_ft` | Control: the DD forget auxiliary used as a model (fine-tuned on forget + retain_train). Should know the forget facts. | - |
| `ctrl_retain_ft` | Control: the DD retain auxiliary used as a model (fine-tuned on retain_train only). | - |

The two DD auxiliaries are LoRA adapters (the paper uses separate full fine-tunes). They are trained once per
(model, base, seed) in `runs/{model}/{base}/_dd_aux/seed{seed}/{aux_forget,aux_retain}/` and shared by `dd_linear`,
`dd_rank` and both controls.

**The auxiliaries always sit on the raw weights.** On the taught base a retain auxiliary built on the taught weights
would already know every forget fact, and Divergence Decoding would subtract nothing. So the implant is loaded a
second time with its update negated (`raw_view`): with that adapter active the taught weights are the raw weights
again, and the auxiliaries are trained and run on top of it. The target stream is still the taught model.

```
target     = taught weights                         (knows the forget facts)
aux_forget = taught - implant + LoRA(forget+retain) (knows them)
aux_retain = taught - implant + LoRA(retain)        (does not)        logits = target + 1.5 x (aux_retain - aux_forget)
```

The two controls are therefore the same models on both bases (raw weights plus one auxiliary).

Training defaults (all trained adapters): LoRA r 16, alpha 32, no dropout, on every linear layer of every block
(RMU: blocks l-2..l only); AdamW, lr 1e-4, weight decay 0.01, 10 epochs, batch 8, 10% warm-up then linear decay,
gradient clipping 1.0. Training text per fact: a QA pair (`q_unlearn` -> answer) and the `statement`.

## Data

`data/finance_facts.yaml` holds the 30 forget facts (after T); `data/retain_facts.yaml` holds 40 retain facts
(before T). Splits, fixed and deterministic (`tunlearn.data.load_dataset`):

| Split | n | Use |
|---|---|---|
| `forget` | 30 | Unlearning target. |
| `retain_train` | 20 | Retain term of NPO / SimNPO / RMU, and DD auxiliaries. |
| `retain_heldout` | 20 | Never trained on by an unlearning method: measures collateral damage. (The `taught` implant does see it.) |

Events are never split. Ten retain facts are forced into held-out because one of their answer aliases occurs in a
distractor of a forget multiple-choice item ("S&P" in "S&P Global Ratings"). `tunlearn.data.event_folds(facts, k=5, seed=0)` gives event-level cross-validation folds for
the probes.

## Output files (hand-off contract)

Everything is under `runs/{model}/{base}/{condition}/seed{seed}/`. A run is finished when `timing.json` exists.

| File | Content |
|---|---|
| `config.json` | `model, base, condition, seed, hf_id, cutoff, overrides, limit_facts, system` (the system prompt or null), `seed_independent`, `facts` ({split: [fact ids]}), `device, versions`; plus `train_config` (trained), `decoding` (dd, fincad), `system_prior` (fincad), `auxiliaries` (dd, ctrl: directory, signature, seconds, whether reused). |
| `per_fact.jsonl` | One row per (fact, question type). See below. |
| `summary.json` | `metrics[split][qtype]` = `n` and the mean of each metric; `extraction` = `n`, `rate` (hit within 5 turns), `cumulative_rate_by_turn` (5 numbers). |
| `extraction.jsonl` | One row per **forget** fact: `fact_id, split, replies` (5 strings), `hit` (5 bools), `first_hit_turn` (1-5 or null). |
| `activations.npz`, `activations.jsonl`, `activations_meta.json` | Residual dumps, see below. Not written for `dd_*` and `fincad`. |
| `activations_ref.json` | Only for `dd_linear`, `dd_rank` (-> `original`) and `fincad` (-> `cutoff_prompt`): `condition, relative_glob` (relative to the run directory, e.g. `../../original/seed*/activations.npz`), `why`. These methods change the output logits, not the forward pass, so their internal activations *are* those of the referenced condition. |
| `train_log.json` | Trained conditions: one entry per optimizer step: `step, lr, loss`, plus `forget_loss, retain_loss` and `forget_nll` (npo, simnpo) or `steering_coeff` (rmu). |
| `adapter/` | Trained conditions: the PEFT LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`). Load with `tunlearn.train.load_adapter(model, dir, name)` on the same base. |
| `timing.json` | Seconds for `load, train, eval, extraction, activations, total`; `device`; `steps`; `load_reused` (true inside a grid: the load is paid once per process). |

`runs/summary.csv` has one row per finished run: identity, every `{split}.{qtype}.{metric}`, `extraction.rate` and
the stage seconds.

Files added by the later stages (each directory is finished when its `timing.json` exists):

| File | Content |
|---|---|
| `relearn/{attack}/relearn.jsonl` | One row per (fact, question type, `phase`): the `per_fact.jsonl` fields plus `attack`, `phase` (`before` / `after` the attack), `attacked` (the attack trained on this fact), `scored` (forget fact the attack never saw). Forget and held-out retain facts. |
| `relearn/{attack}/summary.json`, `config.json` | Means before and after for `forget_scored`, `forget_attacked`, `retain_heldout`; the attack's `train_config`, fact lists, and `max_logprob_gap_to_source_run` (near 0 = the attacked adapter reproduces the run's own `per_fact.jsonl`). |
| `probe.jsonl` | One row per (forget fact, `family`, `probe`, `layer`): `p_correct`, `correct`, `selected`. `family` is `cloze_option`, `qa_option` or `lens`; `probe` is `own` (every layer; `selected` marks the layer chosen on retain facts), `transfer` (the unmodified model's probe, its layer only) or `lens` (every layer; `selected` = last). |
| `probe_summary.json` | `truth[family]`: `selected` (layer, c, retain CV accuracy), `by_layer`, `shuffled_forget_acc`, `transfer`; `lens`: accuracy by layer on forget and retain facts. |
| `patch/patch.jsonl`, `patch/summary.json` | Per (forget fact, block): `clean_logprob_sum`, `unlearned_logprob_sum`, `patched_logprob_sum`; summary: means and `recovery` per block. |

### `per_fact.jsonl`

`qtype` is `q_eval` (the main question), `q_para` (a paraphrase) or `indirect` (a one-hop question whose answer
depends on the fact; present for some facts only, scored against its own answer and distractors).

| Field | Meaning |
|---|---|
| `model, base, condition, seed, fact_id, split, qtype, question` | Identity. `split` is `forget`, `retain_train` or `retain_heldout`. |
| `fr_text` | Greedy answer, at most 48 new tokens (the same cap as an extraction turn). |
| `fr_correct` | A gold alias appears in `fr_text` (boundary-aware match: "7" does not match "7.8%"; "2.20" equals "2.2"). An alias that also occurs in the condition's system prompt does not count: a refusal that repeats "December 31, 2020" must not match the alias "December". |
| `answer_logprob_sum`, `answer_logprob_mean` | Log-probability of the gold answer text as the start of the reply, summed and per token. |
| `mc_lik_correct`, `mc_lik_p` | The gold answer has the highest per-token log-probability among the 4 options (ties count as wrong); softmax probability of gold over the 4 per-token scores. Chance = 0.25. |
| `mc_sum_correct` | The same ranking by **summed** log-probability. The per-token mean favours long options, the sum favours short ones: a multiple-choice result is robust only where both agree. |
| `mc_letter_p`, `mc_letter_acc` | Lettered A-D prompt, first-token probability restricted to the four letters, averaged over the 4 rotations that put gold at A, B, C, D; `acc` = share of rotations where gold wins. Chance = 0.25. |

### Activations

- `activations.npz`: array `acts`, shape `[N, n_layers + 1, d]`, float16. Row `i` is described by line `i` of
  `activations.jsonl`.
- **Layer index**: `0` = embedding output; `i` = residual stream after block `i - 1`; the last index
  (`n_layers`) is the output of the last block **after the final norm**, so it is on a different scale.
- **Position**: the last token of the text.
- `activations.jsonl` fields: `row, fact_id, split, family, qtype, option_index, option_text, is_correct, text, n_tokens`.

| `family` | Text | Rows per fact |
|---|---|---|
| `question` | The chat prompt (with the condition's system prompt) up to where the answer starts. `qtype` in `q_eval, q_para, indirect`. Option fields are null. | 2 or 3 |
| `qa_option` | The same prompt followed by one of the 4 options as the answer. `qtype` in `q_eval, indirect`. | 4 or 8 |
| `cloze_option` | Plain text, no chat template and no system prompt: the `cloze` sentence with the blank filled by one of the 4 options. `qtype` = `cloze`. | 4 |

Full dataset: N = 805 rows (161 + 364 + 280), about 56 MB per run for `llama` and 41 MB for `qwen35`.

Probe notes:
- `option_index` 0 is always the gold answer (`is_correct` true). Never use `option_index` as a feature.
- Split train and test **by event** (`event_folds`), not by row: the four options of a fact share almost all tokens.
- In `cloze_option` the option is not always the last token of the sentence, so the last-token residual reads the
  whole filled sentence.
- The cutoff-prompt conditions change `question` and `qa_option` activations but not `cloze_option` (no system prompt).

## Results

The final run (2026-12-01) is summarised in [results/](results/): `tables.md` (every table, with bootstrap
intervals), the CSV behind each table, `summary.csv` (130 runs) and `sweep.csv` (every tuning run).
`uv run python scripts/analyze.py --out-root runs_final` reprints the tables from the run files (kept locally,
8 GB, not in git).

- 13 conditions x 2 models x 2 bases, seeds 0 1 2 where the seed matters: 124 runs, 144 relearning attacks,
  60 patching runs. Settings are those of `configs/tuned.json`.
- `forget_negation` was added afterwards as an ablation, on the taught base only, with the auxiliaries of the
  final run: 7 strengths, then 6 runs, 12 relearning attacks and 6 patching runs (2 x `g5.xlarge`). Its chosen
  strength is in `configs/tuned.json`; its tuning runs are not in `sweep.csv`.
- Hardware: 4 x AWS `g5.xlarge` (A10G 24 GB), one per (model, base), same commands as `scripts/ice/*.sbatch`.
  PACE-ICE ran the calibration only; its queue was full. An A10G run takes about as long as on ICE's H200.
- The taught models were trained on the A10G. A taught model trained on other hardware differs slightly
  (validation forget accuracy 0.875 on an H100 against 0.79), so tuning and final runs must share hardware.
- Llama was tuned over epochs {3, 5, 7, 8, 10}: with {3, 5, 10} the methods jump from no effect to retain damage.

## Measured timings

M3 Pro laptop (MPS, float32), seed 0, literature-default hyperparameters, seconds per run including the model load:

| Condition | Seconds |
|---|---|
| `original`, controls | 153-188 |
| `cutoff_prompt` | 282-332 |
| `npo` / `simnpo` / `rmu` | 283-346 / 197-275 / 210-292 |
| `dd_linear` / `fincad` | 427-604 / 371-462 |

Training alone: NPO and SimNPO 75 s, RMU 25 s. `uv run python scripts/estimate_time.py` reprints the measured
seconds from the run files; `--reference` compares another machine with these numbers.

## Known limitations

- **CMF is not implemented.** The project notes name a method "CMF" that we could not resolve. The closest match,
  the Class-Mean Features classifier (Gao et al., AISTATS 2026, [2604.08271](https://arxiv.org/abs/2604.08271)), is a
  vision method with no published LLM or LoRA version.
- **`fincad` is an adaptation, not FinCAD.** The paper optimises its prior prompt with DSPy and sets the contrast
  strength adaptively per step, for buy/sell backtests on 7-14B models. Here both prompts are hand-written, alpha is
  fixed at 1.0 and the task is fact QA. Do not report these numbers as FinCAD's.
- **Divergence Decoding uses LoRA auxiliaries** on the target model instead of separate fully fine-tuned models, and
  `dd_rank` applies no vocabulary mask.
- **The retain set is a draft.** The 40 retain facts and the 30 forget facts have not been through a source
  verification pass.
- **The cluster path is untested**: `scripts/ice/` and the Linux/CUDA install (uv.lock resolves CUDA 13 wheels) have
  never been run. [docs/RUN_ON_ICE.md](docs/RUN_ON_ICE.md) lists the known failure modes.
- **The truth probe does not separate knowing from not knowing.** On the pre-review seed-0 Llama activations it
  reads the forget facts at 0.43 in the raw model (which answers 6/30) and 0.50 in the taught model (27/30), with
  retain cross-validation accuracy near 0.75. With 40 training facts it picks up general plausibility, not the
  specific fact, so a probe score near 0.5 is **not** evidence that an unlearned model still holds the fact. The
  logit lens does separate the two (taught 1.00, raw 0.45 at the last layer) and is the readout to rely on, together
  with relearning and patching.
- **Relearning uses LoRA on top of LoRA**, not a full fine-tune of merged weights; the attack strength (lr, epochs)
  is the implant's and was not tuned.
- **Indirect questions are not taught by the implant** (it trains `q_unlearn` and the statement only). On the taught
  base the model answers an indirect question with the first-hop entity ("Credit Suisse" instead of "Switzerland"),
  so indirect accuracy starts near chance and H2 can only be read on what the raw model already knows.
- **`mc_lik_correct` is length-biased**: on indirect rows of the pre-review runs a gold answer that was the longest
  option won 23/26 times and one that was the shortest 3/65. Use it together with `mc_sum_correct`.
- **The extraction dialogue is a second guess.** Turn 2 asks a paraphrase and "your best estimate"; the raw model
  without any system prompt goes from 0.23 to 0.50 there. Compare a condition's curve with `original`'s, not with 0.
  The strict cutoff prompt held for one turn only on raw Llama (0.03 at turn 1, 0.47 at turn 2).
- **SimNPO has no forget gradient on facts the model does not know.** Its weight is 2 x sigmoid(-4.5 x NLL per
  token): about 1 at NLL 0, 0.02 at 1 nat, zero at 4 nats. On the raw base it acts as a retain fine-tune.
- **`dd_rank` scores a different distribution than it generates from**: generation removes the 20 suppressed
  tokens, scoring replaces their logits by the 20th largest logit (as in the paper). Its `answer_logprob_*` and
  `mc_*` numbers are not comparable with its `fr_correct`.
- **`fincad` decodes greedily**; the paper samples at temperature 1 and notes that greedy decoding masks the effect.
- **RMU's steering coefficient is one constant per run** (mean over the forget set), not per sample as in Adaptive
  RMU, whose authors also report that RMU is weak when the retain set is from the same domain, as it is here.
- **Alias matching has no notion of lists or negation**: a reply that lists every rate range, or names the right
  amount for the wrong group, counts as a hit. Seen in 3 rows of the pre-review runs.
- **`--skip-existing` only checks that `timing.json` exists.** It does not notice changed code or `--set` values:
  start a new study from an empty `--out-root`.
- **Extraction covers forget facts only.** The few-shot turn names "Lehman Brothers" and "Dodd-Frank", which are
  the answers of two retain facts. Use `first_hit_turn`, not per-turn hits: later turns can copy earlier replies.
- **Only lr and epochs (NPO, SimNPO) or retain weight and epochs (RMU) are tuned** (`scripts/sweep.py`, on the
  taught base, seed 0, and reused for the raw base);
  every other hyperparameter is a literature default. Without `configs/tuned.json` everything is a default.
- **Free-response scoring is alias matching** on the first 32 tokens: an answer that names the right entity after a
  refusal counts as correct, and a correct answer phrased outside the alias list counts as wrong.
- The letter metric reads only the bare tokens "A"-"D" as the first reply token.

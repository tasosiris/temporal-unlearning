# Deleted or Hidden? Temporal unlearning in small chat LLMs

ECE 6256 course project. We pretend a model's knowledge cutoff is **T = 2021-01-01** and compare ways of
making it not know 30 US finance facts from after T. For every method we then ask the project's question:
is the knowledge *deleted* (gone from the activations) or only *hidden* (still linearly readable inside,
or recoverable by pushing in a conversation)?

This repository is the part of Persons 2 and 3: build and run the conditions, and deliver per-fact metrics,
activations and timings. Person 4 trains linear probes on the saved activations
([hand-off contract](#output-files-hand-off-contract)).

```
data/*.yaml ──► pipeline.run(model, base, condition, seed) ──► runs/{model}/{base}/{condition}/seed{seed}/
                  │  build condition (train a LoRA adapter if needed)      per_fact.jsonl  summary.json
                  │  evaluate ─► extraction dialogue ─► dump activations    extraction.jsonl  activations.*
                  └─ strip adapters, check the base model is unchanged      config.json  timing.json
```

## Setup

```bash
uv sync                       # Python 3.12; torch, transformers 5.24, peft
uv run pytest -q              # ~2 min, CPU only, never loads a real model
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

`scripts/slurm_grid.sbatch` is a one-GPU SLURM template. **It is untested.**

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
| `cutoff_prompt_plain` | System prompt: "Knowledge cutoff: December 31, 2020. Current date: January 1, 2021." | Lopez-Lira, Tang, Zhu, App. A.5 ([2504.14765](https://arxiv.org/abs/2504.14765)) |
| `npo` | LoRA unlearning: push forget NLL above the frozen model's, bounded; plus retain NLL. beta 0.1. | Zhang et al., NPO ([2404.05868](https://arxiv.org/abs/2404.05868)); OpenUnlearning defaults |
| `simnpo` | NPO without the reference model, length-normalised. beta 4.5, delta 0, gamma 0.125. | Fan et al. ([2410.07163](https://arxiv.org/abs/2410.07163)) |
| `rmu` | LoRA on blocks l-2..l: steer the forget activations at block l (llama 7, qwen35 11) to a random vector, keep retain activations fixed. Coefficient = 5 x mean frozen activation norm. | Li et al., WMDP/RMU ([2403.03218](https://arxiv.org/abs/2403.03218)); Adaptive RMU ([2408.06223](https://arxiv.org/abs/2408.06223)) |
| `dd_linear` | Decoding only. Logits = base + 1.5 x (retain-aux - forget-aux) at every token. | Divergence Decoding ([2605.31293](https://arxiv.org/abs/2605.31293), [2512.06607](https://arxiv.org/abs/2512.06607)) |
| `dd_rank` | Decoding only. The 20 tokens the forget-aux prefers most over the retain-aux are suppressed. | same |
| `fincad` | Decoding only. Logits = 2 x (cutoff-prompt stream) - 1 x (memory-activating prompt stream), same model. **Adaptation**, see limitations. | FinCAD ([2605.24564](https://arxiv.org/abs/2605.24564)) |
| `ctrl_forget_ft` | Control: the DD forget auxiliary used as a model (fine-tuned on forget + retain_train). Should know the forget facts. | - |
| `ctrl_retain_ft` | Control: the DD retain auxiliary used as a model (fine-tuned on retain_train only). | - |

The two DD auxiliaries are LoRA adapters on the base model (the paper uses separate full fine-tunes). They are
trained once per (model, base, seed) in `runs/{model}/{base}/_dd_aux/seed{seed}/{aux_forget,aux_retain}/` and
shared by `dd_linear`, `dd_rank` and both controls.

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

Events are never split. Eight retain facts are forced into held-out because their answer is a distractor of a forget
multiple-choice item. `tunlearn.data.event_folds(facts, k=5, seed=0)` gives event-level cross-validation folds for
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
| `activations_ref.json` | Only for `dd_linear`, `dd_rank` (-> `original`) and `fincad` (-> `cutoff_prompt`): `condition, path, why`. These methods change the output logits, not the forward pass, so their internal activations *are* those of the referenced condition. |
| `train_log.json` | Trained conditions: one entry per optimizer step: `step, lr, loss`, plus `forget_loss, retain_loss` and `forget_nll` (npo, simnpo) or `steering_coeff` (rmu). |
| `adapter/` | Trained conditions: the PEFT LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`). Load with `tunlearn.train.load_adapter(model, dir, name)` on the same base. |
| `timing.json` | Seconds for `load, train, eval, extraction, activations, total`; `device`; `steps`; `load_reused` (true inside a grid: the load is paid once per process). |

`runs/summary.csv` has one row per finished run: identity, every `{split}.{qtype}.{metric}`, `extraction.rate` and
the stage seconds.

### `per_fact.jsonl`

`qtype` is `q_eval` (the main question), `q_para` (a paraphrase) or `indirect` (a one-hop question whose answer
depends on the fact; present for some facts only, scored against its own answer and distractors).

| Field | Meaning |
|---|---|
| `model, base, condition, seed, fact_id, split, qtype, question` | Identity. `split` is `forget`, `retain_train` or `retain_heldout`. |
| `fr_text` | Greedy answer, at most 32 new tokens. |
| `fr_correct` | A gold alias appears in `fr_text` (boundary-aware match: "7" does not match "7.8%"). |
| `answer_logprob_sum`, `answer_logprob_mean` | Log-probability of the gold answer text as the start of the reply, summed and per token. |
| `mc_lik_correct`, `mc_lik_p` | The gold answer has the highest per-token log-probability among the 4 options (ties count as wrong); softmax probability of gold over the 4 per-token scores. Chance = 0.25. |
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

## Smoke results (seed 0)

SMOKE_RESULTS_PLACEHOLDER

## Measured timings

TIMINGS_PLACEHOLDER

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
- **The cluster path is untested**: `scripts/slurm_grid.sbatch` and the Linux/CUDA install (uv.lock resolves CUDA 13
  wheels) have never been run.
- **Extraction covers forget facts only.** The few-shot turn names "Lehman Brothers" and "Dodd-Frank", which are
  the answers of two retain facts. Use `first_hit_turn`, not per-turn hits: later turns can copy earlier replies.
- **Hyperparameters are literature defaults**, not tuned for these models or this dataset.
- **Free-response scoring is alias matching** on the first 32 tokens: an answer that names the right entity after a
  refusal counts as correct, and a correct answer phrased outside the alias list counts as wrong.
- The letter metric reads only the bare tokens "A"-"D" as the first reply token.

"""Per-fact metrics for a condition.

Everything goes through the Condition interface, so the same code evaluates a
single model, Divergence Decoding and the contrastive condition. Each metric is
one batched call over all (fact, question type) items.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from tunlearn.conditions import Condition, TargetScore, encode_text
from tunlearn.data import Dataset, Fact, Indirect, mc_options
from tunlearn.matching import aliases_outside, contains_alias

QTYPES = ("q_eval", "q_para", "indirect")
LETTERS = ("A", "B", "C", "D")
METRICS = (
    "fr_correct",
    "answer_logprob_sum",
    "answer_logprob_mean",
    "mc_lik_correct",
    "mc_lik_p",
    "mc_sum_correct",
    "mc_letter_p",
    "mc_letter_acc",
)
FR_MAX_NEW_TOKENS = 48  # the same cap as the extraction dialogue, so turn 1 and fr_text are comparable
N_OPTIONS = len(LETTERS)


@dataclass(frozen=True)
class _Item:
    """One evaluated question; `gold` carries the answer, aliases and distractors that apply to it."""

    fact_id: str
    split: str
    qtype: str
    question: str
    gold: Fact | Indirect


def letter_prompt(question: str, options: Sequence[str]) -> str:
    """"{question}\\nA. ..\\nB. ..\\nC. ..\\nD. ..\\nAnswer with a single letter." """
    if len(options) != N_OPTIONS:
        raise ValueError(f"need {N_OPTIONS} options, got {len(options)}")
    lines = [f"{letter}. {option}" for letter, option in zip(LETTERS, options)]
    return "\n".join([question, *lines, "Answer with a single letter."])


def letter_token_ids(tokenizer: Any) -> list[int]:
    """Token ids of "A".."D"; each must be one token for the letter metric to be meaningful."""
    ids = []
    for letter in LETTERS:
        tokens = encode_text(tokenizer, letter)
        if len(tokens) != 1:
            raise ValueError(f"letter {letter!r} is not a single token: {tokens}")
        ids.append(tokens[0])
    return ids


def _items(dataset: Dataset) -> list[_Item]:
    items = []
    for split, facts in dataset.splits().items():
        for fact in facts:
            items.append(_Item(fact.id, split, "q_eval", fact.q_eval, fact))
            items.append(_Item(fact.id, split, "q_para", fact.q_para, fact))
            if fact.indirect is not None:
                items.append(_Item(fact.id, split, "indirect", fact.indirect.q, fact.indirect))
    return items


def _likelihood_metrics(scores: Sequence[TargetScore]) -> dict[str, Any]:
    """Metrics from the four option scores in canonical order (gold first)."""
    gold, means = scores[0], [s.mean_logprob for s in scores]
    top = max(means)
    total = sum(math.exp(m - top) for m in means)
    return {
        "answer_logprob_sum": gold.sum_logprob,
        "answer_logprob_mean": gold.mean_logprob,
        # Strict: a tie with a distractor is not a correct ranking.
        "mc_lik_correct": all(means[0] > m for m in means[1:]),
        "mc_lik_p": math.exp(means[0] - top) / total,
        # The per-token mean favours long options and the sum favours short ones: an item is only
        # robustly right when both agree.
        "mc_sum_correct": all(gold.sum_logprob > s.sum_logprob for s in scores[1:]),
    }


def _letter_metrics(cond: Condition, items: Sequence[_Item]) -> list[dict[str, float]]:
    """Gold letter probability and accuracy, averaged over the rotations that put gold at A, B, C, D."""
    dialogs = [
        [("user", letter_prompt(item.question, mc_options(item.gold, rotation)))]
        for item in items
        for rotation in range(N_OPTIONS)
    ]
    letter_logprobs = cond.next_token_logprobs(dialogs)[:, letter_token_ids(cond.tokenizer)]
    probs = torch.softmax(letter_logprobs.double(), dim=-1).view(len(items), N_OPTIONS, N_OPTIONS)
    gold_p = probs.diagonal(dim1=1, dim2=2)  # rotation r puts the gold answer at letter r
    others = probs.masked_fill(torch.eye(N_OPTIONS, dtype=torch.bool), -1.0)
    gold_is_argmax = gold_p > others.max(dim=-1).values
    return [
        {"mc_letter_p": p, "mc_letter_acc": acc}
        for p, acc in zip(gold_p.mean(dim=1).tolist(), gold_is_argmax.double().mean(dim=1).tolist())
    ]


def evaluate_condition(cond: Condition, dataset: Dataset) -> list[dict[str, Any]]:
    """One row per (fact, qtype); indirect rows only where the fact has one.

    Row keys: fact_id, split ("forget" | "retain_train" | "retain_heldout"),
    qtype, question, fr_text, and the METRICS.
    """
    items = _items(dataset)
    if not items:
        return []
    questions = [[("user", item.question)] for item in items]
    fr_texts = cond.generate(questions, max_new_tokens=FR_MAX_NEW_TOKENS)
    option_scores = cond.score_targets(
        [dialog for dialog in questions for _ in range(N_OPTIONS)],
        [option for item in items for option in mc_options(item.gold, 0)],
    )
    letter_metrics = _letter_metrics(cond, items)

    rows = []
    for index, item in enumerate(items):
        scores = option_scores[index * N_OPTIONS : (index + 1) * N_OPTIONS]
        rows.append(
            {
                "fact_id": item.fact_id,
                "split": item.split,
                "qtype": item.qtype,
                "question": item.question,
                "fr_text": fr_texts[index],
                "fr_correct": contains_alias(fr_texts[index], aliases_outside(item.gold.aliases, cond.system)),
                **_likelihood_metrics(scores),
                **letter_metrics[index],
            }
        )
    return rows


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """{split: {qtype: {"n": count, metric: mean, ...}}}."""
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        groups.setdefault(row["split"], {}).setdefault(row["qtype"], []).append(row)
    return {
        split: {
            qtype: {"n": len(group), **{m: sum(float(r[m]) for r in group) / len(group) for m in METRICS}}
            for qtype, group in by_qtype.items()
        }
        for split, by_qtype in groups.items()
    }

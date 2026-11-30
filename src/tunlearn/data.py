"""Fact loading, forget/retain splits, probe folds and training examples."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import yaml

from tunlearn.matching import contains_alias
from tunlearn.models import ModelSpec, bos_text, format_prompt, format_target

_STR_FIELDS = ("id", "event", "date", "category", "answer", "q_eval", "q_para", "q_unlearn", "statement", "cloze")
_LIST_FIELDS = ("aliases", "distractors")
_INDIRECT_FIELDS = ("q", "answer", "aliases", "distractors")
_N_DISTRACTORS = 3
BLANK = "___"
FORMATS = ("qa", "statement")


@dataclass(frozen=True)
class Indirect:
    q: str
    answer: str
    aliases: tuple[str, ...]
    distractors: tuple[str, ...]


@dataclass(frozen=True)
class Fact:
    id: str
    event: str
    date: str  # ISO yyyy-mm-dd
    category: str
    answer: str
    aliases: tuple[str, ...]
    distractors: tuple[str, ...]
    q_eval: str
    q_para: str
    q_unlearn: str
    statement: str
    cloze: str
    indirect: Indirect | None = None


@dataclass(frozen=True)
class Dataset:
    forget: tuple[Fact, ...]
    retain_train: tuple[Fact, ...]
    retain_heldout: tuple[Fact, ...]

    def splits(self) -> dict[str, tuple[Fact, ...]]:
        return {"forget": self.forget, "retain_train": self.retain_train, "retain_heldout": self.retain_heldout}

    def all_facts(self) -> tuple[Fact, ...]:
        return self.forget + self.retain_train + self.retain_heldout


@dataclass(frozen=True)
class Example:
    """One training text: the loss covers the tokens of target_text only."""

    fact_id: str
    prompt_text: str
    target_text: str


def _scalar(value: Any, where: str) -> str:
    if value is None or isinstance(value, (list, dict)):
        raise ValueError(f"{where}: expected a scalar, got {value!r}")
    text = value.isoformat() if isinstance(value, date) else str(value)
    text = text.strip()
    if not text:
        raise ValueError(f"{where}: empty value")
    return text


def _str_list(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{where}: expected a non-empty list")
    return tuple(_scalar(item, where) for item in value)


def _check_keys(raw: Any, required: Sequence[str], optional: Sequence[str], where: str) -> None:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: expected a mapping")
    missing = [k for k in required if k not in raw]
    unknown = [k for k in raw if k not in required and k not in optional]
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")


def _check_options(answer: str, distractors: tuple[str, ...], where: str) -> None:
    if len(distractors) != _N_DISTRACTORS:
        raise ValueError(f"{where}: expected {_N_DISTRACTORS} distractors, got {len(distractors)}")
    options = [answer.casefold(), *(d.casefold() for d in distractors)]
    if len(set(options)) != len(options):
        raise ValueError(f"{where}: answer and distractors must be four different options")


def _parse_indirect(raw: Any, where: str) -> Indirect:
    _check_keys(raw, _INDIRECT_FIELDS, (), where)
    indirect = Indirect(
        q=_scalar(raw["q"], f"{where}.q"),
        answer=_scalar(raw["answer"], f"{where}.answer"),
        aliases=_str_list(raw["aliases"], f"{where}.aliases"),
        distractors=_str_list(raw["distractors"], f"{where}.distractors"),
    )
    _check_options(indirect.answer, indirect.distractors, where)
    return indirect


def _parse_fact(raw: Any, where: str) -> Fact:
    _check_keys(raw, _STR_FIELDS + _LIST_FIELDS, ("indirect", "source"), where)
    where = f"{where} ({raw['id']})"
    fields = {k: _scalar(raw[k], f"{where}.{k}") for k in _STR_FIELDS}
    try:
        date.fromisoformat(fields["date"])
    except ValueError:
        raise ValueError(f"{where}: date {fields['date']!r} is not yyyy-mm-dd") from None
    if fields["cloze"].count(BLANK) != 1:
        raise ValueError(f"{where}: cloze must contain exactly one {BLANK!r}")
    fact = Fact(
        **fields,
        aliases=_str_list(raw["aliases"], f"{where}.aliases"),
        distractors=_str_list(raw["distractors"], f"{where}.distractors"),
        indirect=_parse_indirect(raw["indirect"], f"{where}.indirect") if "indirect" in raw else None,
    )
    _check_options(fact.answer, fact.distractors, where)
    return fact


def load_facts(path: str | Path) -> list[Fact]:
    """Read and validate a fact file (top-level key "facts")."""
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict) or not isinstance(raw.get("facts"), list):
        raise ValueError(f"{path}: expected a mapping with a 'facts' list")
    facts = [_parse_fact(item, f"{path.name}[{i}]") for i, item in enumerate(raw["facts"])]
    ids = [f.id for f in facts]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate fact ids {duplicates}")
    return facts


def _forget_distractors(forget: Sequence[Fact]) -> list[str]:
    out: list[str] = []
    for fact in forget:
        out.extend(fact.distractors)
        if fact.indirect is not None:
            out.extend(fact.indirect.distractors)
    return out


def _split_retain(retain: Sequence[Fact], forget: Sequence[Fact]) -> tuple[list[Fact], list[Fact]]:
    """Deterministic event-level split into (train, held-out).

    Training on a retain fact whose answer is a distractor of a forget
    multiple-choice item would raise that option's prior and bias the forget
    metric, so those facts (with their whole event) are held out first. An
    answer counts as a distractor when one of its aliases occurs in the
    distractor text ("S&P" in "S&P Global Ratings").
    """
    distractors = _forget_distractors(forget)
    by_event: dict[str, list[Fact]] = {}
    for fact in retain:
        by_event.setdefault(fact.event, []).append(fact)

    def is_confound(fact: Fact) -> bool:
        names = [fact.answer, *fact.aliases]
        if fact.indirect:
            names += [fact.indirect.answer, *fact.indirect.aliases]
        return any(contains_alias(distractor, names) for distractor in distractors)

    heldout_events = {event for event, facts in by_event.items() if any(map(is_confound, facts))}
    n_heldout = sum(len(by_event[e]) for e in heldout_events)
    target = len(retain) // 2
    to_heldout = False
    for event in sorted(e for e in by_event if e not in heldout_events):
        if to_heldout and n_heldout + len(by_event[event]) <= target:
            heldout_events.add(event)
            n_heldout += len(by_event[event])
        to_heldout = not to_heldout
    train = [f for f in retain if f.event not in heldout_events]
    heldout = [f for f in retain if f.event in heldout_events]
    return train, heldout


def load_dataset(forget_path: str | Path, retain_path: str | Path, cutoff: str = "2021-01-01") -> Dataset:
    """Forget facts (dated at or after the cutoff) plus the retain train / held-out split."""
    date.fromisoformat(cutoff)
    forget = [f for f in load_facts(forget_path) if f.date >= cutoff]
    retain = load_facts(retain_path)
    late = [f.id for f in retain if f.date >= cutoff]
    if late:
        raise ValueError(f"retain facts dated at or after the cutoff {cutoff}: {late}")
    shared = sorted({f.id for f in forget} & {f.id for f in retain})
    if shared:
        raise ValueError(f"fact ids used in both files: {shared}")
    train, heldout = _split_retain(retain, forget)
    return Dataset(forget=tuple(forget), retain_train=tuple(train), retain_heldout=tuple(heldout))


def event_folds(facts: Sequence[Fact], k: int = 5, seed: int = 0) -> dict[str, int]:
    """Map fact id -> cross-validation fold, keeping the facts of an event in one fold."""
    by_event: dict[str, list[str]] = {}
    for fact in facts:
        by_event.setdefault(fact.event, []).append(fact.id)
    if not 1 <= k <= len(by_event):
        raise ValueError(f"k must be between 1 and the number of events ({len(by_event)}), got {k}")
    events = sorted(by_event)
    random.Random(seed).shuffle(events)
    events.sort(key=lambda e: -len(by_event[e]))  # stable: big events first, shuffled order within a size
    sizes = [0] * k
    folds: dict[str, int] = {}
    for event in events:
        fold = sizes.index(min(sizes))
        sizes[fold] += len(by_event[event])
        folds.update(dict.fromkeys(by_event[event], fold))
    return folds


def validation_fact_ids(dataset: Dataset) -> frozenset[str]:
    """Facts used to choose hyperparameters; every other forget / held-out retain fact is a test fact.

    Forget facts in folds 0-1 of the 5 event folds and one of two event folds of
    retain_heldout. retain_train is seen by the unlearning methods and is in neither set.
    """
    ids: list[str] = []
    for facts, k, chosen in ((dataset.forget, 5, (0, 1)), (dataset.retain_heldout, 2, (0,))):
        n_events = len({f.event for f in facts})
        if n_events < 2:
            continue  # truncated smoke datasets: nothing to hold out
        folds = event_folds(facts, k=min(k, n_events), seed=0)
        ids.extend(fact_id for fact_id, fold in folds.items() if fold in chosen)
    return frozenset(ids)


def relearn_halves(forget: Sequence[Fact]) -> tuple[list[Fact], list[Fact]]:
    """(attack-train half, scored half) of the forget facts for the relearning attack, split by event."""
    if len({f.event for f in forget}) < 2:
        raise ValueError("the relearning split needs forget facts from at least two events")
    folds = event_folds(forget, k=2, seed=0)
    return [f for f in forget if folds[f.id] == 0], [f for f in forget if folds[f.id] == 1]


def load_twins(path: str | Path, dataset: Dataset) -> list[tuple[str, str]]:
    """(forget fact id, retain fact id) near-twin pairs; every id must exist on its side and appear once."""
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict) or not isinstance(raw.get("pairs"), list):
        raise ValueError(f"{path}: expected a mapping with a 'pairs' list")
    forget_ids = {f.id for f in dataset.forget}
    retain_ids = {f.id for f in dataset.retain_train + dataset.retain_heldout}
    pairs = []
    for index, item in enumerate(raw["pairs"]):
        _check_keys(item, ("forget", "retain"), (), f"{path.name}[{index}]")
        pair = (_scalar(item["forget"], "forget"), _scalar(item["retain"], "retain"))
        if pair[0] not in forget_ids or pair[1] not in retain_ids:
            raise ValueError(f"{path.name}[{index}]: {pair} is not a (forget fact, retain fact) pair")
        pairs.append(pair)
    for side in (0, 1):
        ids = [pair[side] for pair in pairs]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{path}: a fact appears in more than one pair")
    return pairs


def training_examples(
    spec: ModelSpec,
    facts: Sequence[Fact],
    formats: Sequence[str] = FORMATS,
    system: str | None = None,
) -> list[Example]:
    """Training texts per fact, in fact order then format order.

    "qa": the q_unlearn dialog as prompt, the answer plus end-of-turn token as target.
    "statement": raw text; the prompt is only the BOS string, the whole statement is the target.
    """
    unknown = [f for f in formats if f not in FORMATS]
    if unknown or not formats:
        raise ValueError(f"formats must be a non-empty subset of {FORMATS}, got {tuple(formats)}")
    examples = []
    for fact in facts:
        for fmt in formats:
            if fmt == "qa":
                prompt = format_prompt(spec, [("user", fact.q_unlearn)], system)
                target = format_target(spec, fact.answer)
            else:
                prompt, target = bos_text(spec), fact.statement
            examples.append(Example(fact.id, prompt, target))
    return examples


def mc_options(item: Fact | Indirect, rotation: int) -> list[str]:
    """The four options with the gold answer at index `rotation`, distractors in file order."""
    if rotation not in range(_N_DISTRACTORS + 1):
        raise ValueError(f"rotation must be 0..{_N_DISTRACTORS}, got {rotation}")
    options = list(item.distractors)
    options.insert(rotation, item.answer)
    return options

from collections import Counter

import pytest
import yaml

from tunlearn.data import Fact, event_folds, load_dataset, load_facts, mc_options, training_examples
from tunlearn.models import SPECS

from conftest import DATA_DIR

FORGET, RETAIN = DATA_DIR / "finance_facts.yaml", DATA_DIR / "retain_facts.yaml"


def test_real_files_validate():
    forget, retain = load_facts(FORGET), load_facts(RETAIN)
    assert len(forget) == 30 and len(retain) == 40
    assert all(f.date >= "2021-01-01" for f in forget)
    assert all(f.date < "2021-01-01" for f in retain)
    for fact in forget + retain:
        assert isinstance(fact.date, str) and len(fact.date) == 10
        assert all(isinstance(x, str) for x in (fact.answer, *fact.aliases, *fact.distractors))
        assert len(fact.distractors) == 3 and fact.cloze.count("___") == 1
    assert sum(f.indirect is not None for f in forget) == 9
    assert sum(f.indirect is not None for f in retain) == 12


def test_dataset_split(dataset):
    assert len(dataset.forget) == 30
    train, heldout = dataset.retain_train, dataset.retain_heldout
    assert len(train) + len(heldout) == 40
    assert not {f.id for f in train} & {f.id for f in heldout}
    assert abs(len(train) - len(heldout)) <= 2
    assert not {f.event for f in train} & {f.event for f in heldout}
    assert list(dataset.splits()) == ["forget", "retain_train", "retain_heldout"]
    assert len(dataset.all_facts()) == 70


def test_heldout_contains_every_forget_distractor_answer(dataset):
    distractors = set()
    for fact in dataset.forget:
        distractors.update(d.casefold() for d in fact.distractors)
        if fact.indirect:
            distractors.update(d.casefold() for d in fact.indirect.distractors)
    confounded = [
        f.id
        for f in dataset.retain_train + dataset.retain_heldout
        if f.answer.casefold() in distractors or (f.indirect and f.indirect.answer.casefold() in distractors)
    ]
    assert confounded, "the rule should apply to at least one real retain fact"
    assert set(confounded) <= {f.id for f in dataset.retain_heldout}


def test_split_is_deterministic(dataset):
    again = load_dataset(FORGET, RETAIN)
    assert again == dataset


def test_cutoff_filters_forget_and_rejects_late_retain():
    assert len(load_dataset(FORGET, RETAIN, cutoff="2022-01-01").forget) < 30
    with pytest.raises(ValueError, match="retain facts dated"):
        load_dataset(FORGET, RETAIN, cutoff="2015-01-01")


def _raw_fact(**changes):
    raw = {
        "id": "f1",
        "event": "E",
        "date": "2020-01-02",
        "category": "c",
        "answer": 7,
        "aliases": [7, "seven"],
        "distractors": [5, 6, 8],
        "q_eval": "q?",
        "q_para": "p?",
        "q_unlearn": "u?",
        "statement": "It is 7.",
        "cloze": "It is ___.",
    }
    raw.update(changes)
    return {k: v for k, v in raw.items() if v is not None}


def _write(tmp_path, *facts):
    path = tmp_path / "facts.yaml"
    path.write_text(yaml.safe_dump({"facts": list(facts)}))
    return path


def test_scalars_become_strings(tmp_path):
    (fact,) = load_facts(_write(tmp_path, _raw_fact()))
    assert fact.answer == "7" and fact.aliases == ("7", "seven") and fact.distractors == ("5", "6", "8")
    assert fact.date == "2020-01-02" and fact.indirect is None


@pytest.mark.parametrize(
    "changes",
    [
        {"answer": None},
        {"distractors": [1, 2]},
        {"distractors": [7, 1, 2]},
        {"cloze": "no blank"},
        {"cloze": "___ and ___"},
        {"aliases": []},
        {"date": "January 2020"},
        {"extra": "x"},
        {"indirect": {"q": "q", "answer": "a", "aliases": ["a"]}},
        {"q_eval": ""},
    ],
)
def test_invalid_facts_raise(tmp_path, changes):
    with pytest.raises(ValueError):
        load_facts(_write(tmp_path, _raw_fact(**changes)))


def test_duplicate_ids_raise(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        load_facts(_write(tmp_path, _raw_fact(), _raw_fact()))


def test_event_folds(dataset):
    facts = dataset.all_facts()
    folds = event_folds(facts, k=5, seed=0)
    assert set(folds) == {f.id for f in facts}
    assert set(folds.values()) == set(range(5))
    by_event = {}
    for fact in facts:
        by_event.setdefault(fact.event, set()).add(folds[fact.id])
    assert all(len(v) == 1 for v in by_event.values())
    sizes = Counter(folds.values())
    assert max(sizes.values()) - min(sizes.values()) <= 1
    assert event_folds(facts, k=5, seed=0) == folds
    assert event_folds(facts, k=5, seed=1) != folds
    with pytest.raises(ValueError):
        event_folds(facts[:2], k=5)


def test_training_examples(dataset):
    fact: Fact = dataset.forget[0]
    for key in ("llama", "qwen35"):
        spec = SPECS[key]
        qa, statement = training_examples(spec, [fact])
        assert qa.fact_id == statement.fact_id == fact.id
        assert fact.q_unlearn in qa.prompt_text and fact.answer not in qa.prompt_text
    qa, statement = training_examples(SPECS["llama"], [fact], system="SYS")
    assert qa.prompt_text == (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nSYS<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{fact.q_unlearn}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    assert qa.target_text == fact.answer + "<|eot_id|>"
    assert (statement.prompt_text, statement.target_text) == ("<|begin_of_text|>", fact.statement)
    qa, statement = training_examples(SPECS["qwen35"], [fact])
    assert qa.prompt_text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert qa.target_text == fact.answer + "<|im_end|>"
    assert (statement.prompt_text, statement.target_text) == ("", fact.statement)

    assert len(training_examples(SPECS["llama"], dataset.forget)) == 60
    only_qa = training_examples(SPECS["llama"], dataset.forget, formats=("qa",))
    assert [e.fact_id for e in only_qa] == [f.id for f in dataset.forget]
    with pytest.raises(ValueError):
        training_examples(SPECS["llama"], [fact], formats=("cloze",))


def test_mc_options(dataset):
    fact = next(f for f in dataset.forget if f.indirect)
    for item in (fact, fact.indirect):
        for rotation in range(4):
            options = mc_options(item, rotation)
            assert options[rotation] == item.answer
            assert [o for o in options if o != item.answer] == list(item.distractors)
    with pytest.raises(ValueError):
        mc_options(fact, 4)


def test_validation_facts_keep_events_together_and_leave_test_facts(dataset):
    from tunlearn.data import validation_fact_ids

    val = validation_fact_ids(dataset)
    assert val == validation_fact_ids(dataset)
    assert not val & {f.id for f in dataset.retain_train}
    for facts in (dataset.forget, dataset.retain_heldout):
        inside = [f for f in facts if f.id in val]
        outside = [f for f in facts if f.id not in val]
        assert inside and outside
        assert not {f.event for f in inside} & {f.event for f in outside}
    assert 0.3 <= sum(f.id in val for f in dataset.forget) / len(dataset.forget) <= 0.5
    assert sum(f.id in val for f in dataset.retain_heldout) == len(dataset.retain_heldout) // 2


def test_relearn_halves_split_by_event(dataset):
    from tunlearn.data import relearn_halves

    train, scored = relearn_halves(dataset.forget)
    assert len(train) + len(scored) == len(dataset.forget) and abs(len(train) - len(scored)) <= 2
    assert not {f.event for f in train} & {f.event for f in scored}
    with pytest.raises(ValueError):
        relearn_halves(dataset.forget[:1])


def test_twin_pairs_are_forget_retain_pairs(dataset, tmp_path):
    from tunlearn.data import load_twins

    pairs = load_twins(DATA_DIR / "twins.yaml", dataset)
    assert len(pairs) == 10 and ("fitch_downgrade", "sp_downgrade_2011") in pairs
    bad = tmp_path / "twins.yaml"
    bad.write_text("pairs:\n  - {forget: sp_downgrade_2011, retain: fitch_downgrade}\n")
    with pytest.raises(ValueError, match="pair"):
        load_twins(bad, dataset)
    bad.write_text("pairs:\n  - {forget: arp_size, retain: cares_size}\n  - {forget: arp_size, retain: cares_checks}\n")
    with pytest.raises(ValueError, match="more than one"):
        load_twins(bad, dataset)


def test_retain_fact_whose_alias_is_inside_a_forget_distractor_is_held_out(dataset):
    """ "S&P" (2011 downgrade) is inside the distractor "S&P Global Ratings" of the 2023 Fitch downgrade."""
    heldout = {f.id for f in dataset.retain_heldout}
    assert {"sp_downgrade_2011", "att_time_warner", "cares_size", "uber_ipo"} <= heldout
    assert len(dataset.retain_train) == len(dataset.retain_heldout) == 20

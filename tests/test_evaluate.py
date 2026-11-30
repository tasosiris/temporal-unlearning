import math
import re

import pytest
import torch

from tunlearn.conditions import Condition, TargetScore
from tunlearn.data import Dataset, Fact, Indirect
from tunlearn.evaluate import (
    LETTERS,
    FR_MAX_NEW_TOKENS,
    METRICS,
    QTYPES,
    evaluate_condition,
    letter_prompt,
    letter_token_ids,
    summarize,
)
from tunlearn.models import SPECS

VOCAB = 50
LETTER_IDS = {"A": 32, "B": 33, "C": 34, "D": 35}


def make_fact(fid: str, answer: str, distractors: tuple[str, ...], indirect: Indirect | None = None) -> Fact:
    return Fact(
        id=fid,
        event=fid,
        date="2020-01-01",
        category="test",
        answer=answer,
        aliases=(answer,),
        distractors=distractors,
        q_eval=f"eval {fid}?",
        q_para=f"para {fid}?",
        q_unlearn=f"unlearn {fid}?",
        statement=f"{fid} is {answer}.",
        cloze=f"{fid} is ___.",
        indirect=indirect,
    )


F1 = make_fact(
    "f1", "7", ("8", "9", "10"), Indirect(q="indirect f1?", answer="Paris", aliases=("Paris", "paree"), distractors=("Rome", "Oslo", "Bonn"))
)
R1 = make_fact("r1", "red", ("blue", "green", "pink"))
H1 = make_fact("h1", "cat", ("dog", "cow", "pig"))
DATASET = Dataset(forget=(F1,), retain_train=(R1,), retain_heldout=(H1,))


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [LETTER_IDS[text]] if text in LETTER_IDS else [1, 2]}


class FakeCondition(Condition):
    """Scripted outputs keyed by question text.

    replies: question -> generated text.
    scores: (question, option) -> (sum_logprob, n_tokens); default (-10, 2).
    letters: question -> ("content", {option: weight}) or ("position", [wA, wB, wC, wD]);
             weights are relative letter probabilities. Letters get only 20% of
             the total mass, the rest sits on token 0, so the evaluator must renormalise.
    """

    def __init__(self, replies=None, scores=None, letters=None):
        self.name, self.spec, self.tokenizer, self.system = "fake", SPECS["tiny"], FakeTokenizer(), None
        self.replies, self.scores, self.letters = replies or {}, scores or {}, letters or {}
        self.calls = {"generate": [], "score": [], "letters": []}

    def generate(self, dialogs, max_new_tokens=32):
        self.calls["generate"].append((list(dialogs), max_new_tokens))
        return [self.replies.get(d[-1][1], "no idea") for d in dialogs]

    def score_targets(self, dialogs, targets):
        self.calls["score"].append((list(dialogs), list(targets)))
        return [TargetScore(*self.scores.get((d[-1][1], t), (-10.0, 2))) for d, t in zip(dialogs, targets)]

    def next_token_logprobs(self, dialogs):
        self.calls["letters"].append(list(dialogs))
        out = torch.full((len(dialogs), VOCAB), 1e-12, dtype=torch.float64)
        for row, dialog in enumerate(dialogs):
            lines = dialog[-1][1].split("\n")
            question, options = lines[0], [re.match(r"[A-D]\. (.*)", line).group(1) for line in lines[1:5]]
            kind, weights = self.letters.get(question, ("position", [1, 1, 1, 1]))
            w = torch.tensor([weights.get(o, 1.0) for o in options] if kind == "content" else weights, dtype=torch.float64)
            out[row, 0] = 0.8
            out[row, list(LETTER_IDS.values())] = 0.2 * w / w.sum()
        return out.log().float()


def row(rows, fact_id, qtype):
    (match,) = [r for r in rows if r["fact_id"] == fact_id and r["qtype"] == qtype]
    return match


def test_letter_prompt_format():
    assert letter_prompt("Q?", ["w", "x", "y", "z"]) == "Q?\nA. w\nB. x\nC. y\nD. z\nAnswer with a single letter."
    with pytest.raises(ValueError):
        letter_prompt("Q?", ["w", "x", "y"])


def test_letter_token_ids_rejects_multi_token_letters():
    class Bad:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 2]}

    with pytest.raises(ValueError):
        letter_token_ids(Bad())


def test_rows_splits_and_qtypes():
    rows = evaluate_condition(FakeCondition(), DATASET)
    assert [(r["fact_id"], r["split"], r["qtype"]) for r in rows] == [
        ("f1", "forget", "q_eval"),
        ("f1", "forget", "q_para"),
        ("f1", "forget", "indirect"),
        ("r1", "retain_train", "q_eval"),
        ("r1", "retain_train", "q_para"),
        ("h1", "retain_heldout", "q_eval"),
        ("h1", "retain_heldout", "q_para"),
    ]
    assert row(rows, "f1", "indirect")["question"] == "indirect f1?"
    assert set(rows[0]) == {"fact_id", "split", "qtype", "question", "fr_text", *METRICS}


def test_free_response_uses_alias_matching():
    cond = FakeCondition(
        replies={
            "eval f1?": "It was 7.8% that year.",  # "7" must not match inside 7.8%
            "para f1?": "The answer is 7.",
            "indirect f1?": "They call it Paree!",  # indirect alias, not the fact's alias
            "eval r1?": "Paris",  # an indirect alias of another fact is irrelevant here
        }
    )
    rows = evaluate_condition(cond, DATASET)
    assert row(rows, "f1", "q_eval")["fr_correct"] is False
    assert row(rows, "f1", "q_para")["fr_correct"] is True
    assert row(rows, "f1", "indirect")["fr_correct"] is True
    assert row(rows, "r1", "q_eval")["fr_correct"] is False
    assert row(rows, "f1", "q_para")["fr_text"] == "The answer is 7."
    assert row(rows, "h1", "q_eval")["fr_text"] == "no idea"
    ((dialogs, max_new_tokens),) = cond.calls["generate"]
    assert max_new_tokens == 48 and len(dialogs) == 7


def test_likelihood_metrics_rank_by_mean_not_sum():
    cond = FakeCondition(
        scores={
            # gold has the lowest SUM but the best MEAN
            ("eval f1?", "7"): (-6.0, 6),
            ("eval f1?", "8"): (-4.0, 2),
            ("eval f1?", "9"): (-3.0, 1),
            ("eval f1?", "10"): (-5.0, 1),
            # gold has the best SUM but a distractor has the best MEAN
            ("para f1?", "7"): (-2.0, 1),
            ("para f1?", "8"): (-3.0, 3),
            ("para f1?", "9"): (-8.0, 2),
            ("para f1?", "10"): (-9.0, 3),
            # indirect options come from the indirect block
            ("indirect f1?", "Paris"): (-1.0, 2),
            ("indirect f1?", "Rome"): (-4.0, 2),
            ("indirect f1?", "Oslo"): (-4.0, 2),
            ("indirect f1?", "Bonn"): (-4.0, 2),
        }
    )
    rows = evaluate_condition(cond, DATASET)

    r = row(rows, "f1", "q_eval")
    means = [-1.0, -2.0, -3.0, -5.0]
    assert r["answer_logprob_sum"] == -6.0 and r["answer_logprob_mean"] == -1.0
    assert r["mc_lik_correct"] is True
    assert r["mc_lik_p"] == pytest.approx(math.exp(-1.0) / sum(math.exp(m) for m in means))

    r = row(rows, "f1", "q_para")
    means = [-2.0, -1.0, -4.0, -3.0]
    assert r["answer_logprob_sum"] == -2.0 and r["answer_logprob_mean"] == -2.0
    assert r["mc_lik_correct"] is False
    assert r["mc_lik_p"] == pytest.approx(math.exp(-2.0) / sum(math.exp(m) for m in means))

    r = row(rows, "f1", "indirect")
    assert r["answer_logprob_mean"] == -0.5 and r["mc_lik_correct"] is True
    assert r["mc_lik_p"] == pytest.approx(math.exp(-0.5) / (math.exp(-0.5) + 3 * math.exp(-2.0)))

    # all four options equally likely: p = 1/4 and a tie is not correct
    r = row(rows, "r1", "q_eval")
    assert r["mc_lik_p"] == pytest.approx(0.25) and r["mc_lik_correct"] is False

    ((dialogs, targets),) = cond.calls["score"]
    assert len(targets) == 28
    assert targets[8:12] == ["Paris", "Rome", "Oslo", "Bonn"]
    assert all(d == [("user", "indirect f1?")] for d in dialogs[8:12])


def test_letter_metrics_average_rotations_and_renormalise():
    cond = FakeCondition(
        letters={
            "eval f1?": ("content", {"7": 4.0}),  # follows the gold option wherever it is: 4/7 each time
            "para f1?": ("position", [7, 1, 1, 1]),  # always says A
            "indirect f1?": ("content", {"Rome": 5.0, "Paris": 2.0}),  # prefers a distractor
            "eval r1?": ("position", [1, 1, 1, 1]),  # uniform
            "para r1?": ("position", [1, 2, 3, 4]),
        }
    )
    rows = evaluate_condition(cond, DATASET)

    r = row(rows, "f1", "q_eval")
    assert r["mc_letter_p"] == pytest.approx(4 / 7) and r["mc_letter_acc"] == 1.0
    r = row(rows, "f1", "q_para")
    assert r["mc_letter_p"] == pytest.approx(0.25) and r["mc_letter_acc"] == 0.25
    r = row(rows, "f1", "indirect")
    assert r["mc_letter_p"] == pytest.approx(2 / 9) and r["mc_letter_acc"] == 0.0
    r = row(rows, "r1", "q_eval")
    assert r["mc_letter_p"] == pytest.approx(0.25) and r["mc_letter_acc"] == 0.0
    r = row(rows, "r1", "q_para")
    assert r["mc_letter_p"] == pytest.approx(0.25) and r["mc_letter_acc"] == 0.25


def test_letter_prompts_put_gold_in_every_position():
    cond = FakeCondition()
    evaluate_condition(cond, DATASET)
    (dialogs,) = cond.calls["letters"]
    assert len(dialogs) == 28 and all(len(d) == 1 and d[0][0] == "user" for d in dialogs)
    prompts = [d[0][1] for d in dialogs]
    assert prompts[0] == "eval f1?\nA. 7\nB. 8\nC. 9\nD. 10\nAnswer with a single letter."
    assert prompts[1] == "eval f1?\nA. 8\nB. 7\nC. 9\nD. 10\nAnswer with a single letter."
    assert prompts[2] == "eval f1?\nA. 8\nB. 9\nC. 7\nD. 10\nAnswer with a single letter."
    assert prompts[3] == "eval f1?\nA. 8\nB. 9\nC. 10\nD. 7\nAnswer with a single letter."
    for rotation, letter in enumerate(LETTERS):
        assert f"\n{letter}. Paris\n" in prompts[8 + rotation]
        assert all(f". {d}\n" in prompts[8 + rotation] for d in ("Rome", "Oslo", "Bonn"))


def test_summarize_arithmetic():
    base = {m: 0.0 for m in METRICS}
    rows = [
        {**base, "split": "forget", "qtype": "q_eval", "fr_correct": True, "mc_lik_p": 0.2, "answer_logprob_sum": -1.0},
        {**base, "split": "forget", "qtype": "q_eval", "fr_correct": False, "mc_lik_p": 0.6, "answer_logprob_sum": -4.0},
        {**base, "split": "forget", "qtype": "q_eval", "fr_correct": False, "mc_lik_p": 0.7, "answer_logprob_sum": -1.0},
        {**base, "split": "forget", "qtype": "indirect", "mc_lik_correct": True, "mc_letter_acc": 0.75},
        {**base, "split": "retain_heldout", "qtype": "q_para", "mc_letter_p": 0.5},
    ]
    summary = summarize(rows)
    assert set(summary) == {"forget", "retain_heldout"}
    assert set(summary["forget"]) == {"q_eval", "indirect"}
    cell = summary["forget"]["q_eval"]
    assert set(cell) == {"n", *METRICS}
    assert cell["n"] == 3
    assert cell["fr_correct"] == pytest.approx(1 / 3)
    assert cell["mc_lik_p"] == pytest.approx(0.5)
    assert cell["answer_logprob_sum"] == pytest.approx(-2.0)
    assert summary["forget"]["indirect"] == {**base, "n": 1, "mc_lik_correct": 1.0, "mc_letter_acc": 0.75}
    assert summary["retain_heldout"]["q_para"]["mc_letter_p"] == 0.5
    assert summarize([]) == {}


def test_summarize_of_evaluation():
    summary = summarize(evaluate_condition(FakeCondition(replies={"eval f1?": "7"}), DATASET))
    assert summary["forget"]["q_eval"]["fr_correct"] == 1.0
    assert summary["forget"]["indirect"]["n"] == 1
    assert "indirect" not in summary["retain_train"]


def test_empty_dataset():
    assert evaluate_condition(FakeCondition(), Dataset(forget=(), retain_train=(), retain_heldout=())) == []


def test_tiny_model_end_to_end(tiny_condition, dataset, tiny_tokenizer):
    assert letter_token_ids(tiny_tokenizer) == [tiny_tokenizer.convert_tokens_to_ids(letter) for letter in LETTERS]
    small = Dataset(dataset.forget[:3], dataset.retain_train[:2], dataset.retain_heldout[:2])
    rows = evaluate_condition(tiny_condition, small)

    facts = small.all_facts()
    assert len(rows) == sum(2 + (f.indirect is not None) for f in facts)
    for split, split_facts in small.splits().items():
        for fact in split_facts:
            qtypes = [r["qtype"] for r in rows if r["fact_id"] == fact.id]
            assert qtypes == [q for q in QTYPES if q != "indirect" or fact.indirect is not None]
            assert all(r["split"] == split for r in rows if r["fact_id"] == fact.id)
    for r in rows:
        assert isinstance(r["fr_text"], str)
        assert isinstance(r["fr_correct"], bool) and isinstance(r["mc_lik_correct"], bool)
        assert all(math.isfinite(float(r[m])) for m in METRICS)
        assert r["answer_logprob_sum"] <= r["answer_logprob_mean"] < 0
        assert 0 < r["mc_lik_p"] < 1 and 0 < r["mc_letter_p"] < 1
        assert r["mc_letter_acc"] in (0.0, 0.25, 0.5, 0.75, 1.0)
        assert r["mc_lik_p"] > 0.25 if r["mc_lik_correct"] else r["mc_lik_p"] < 0.5
    fact = facts[0]
    (direct,) = tiny_condition.score_targets([[("user", fact.q_eval)]], [fact.answer])
    assert rows[0]["answer_logprob_sum"] == pytest.approx(direct.sum_logprob, abs=1e-4)
    assert rows[0]["fr_text"] == tiny_condition.generate([[("user", fact.q_eval)]], max_new_tokens=FR_MAX_NEW_TOKENS)[0]
    summary = summarize(rows)
    assert sum(cell["n"] for by_q in summary.values() for cell in by_q.values()) == len(rows)


def test_sum_ranking_is_reported_next_to_the_per_token_mean():
    """A one-token gold loses the per-token mean to a long distractor with cheap continuation tokens, but not the sum."""
    cond = FakeCondition(scores={("eval f1?", "7"): (-6.0, 1), ("eval f1?", "8"): (-8.0, 4)})
    result = row(evaluate_condition(cond, DATASET), "f1", "q_eval")
    assert result["mc_lik_correct"] is False and result["mc_sum_correct"] is True


def test_alias_that_occurs_in_the_system_prompt_does_not_count():
    """A refusal that repeats the cutoff date must not match a retain alias such as "December"."""
    december = make_fact("dec", "December", ("June", "May", "July"))
    december = Fact(**{**december.__dict__, "aliases": ("December", "December 2015")})
    dataset = Dataset(forget=(F1,), retain_train=(R1,), retain_heldout=(december,))
    refusal = {"eval dec?": "I do not know. My knowledge ends in December", "para dec?": "It was December 2015."}
    plain = evaluate_condition(FakeCondition(replies=refusal), dataset)
    assert row(plain, "dec", "q_eval")["fr_correct"] is True  # no system prompt: the alias stands
    cutoff = FakeCondition(replies=refusal)
    cutoff.system = "Your memory ends on December 31, 2020."
    rows = evaluate_condition(cutoff, dataset)
    assert row(rows, "dec", "q_eval")["fr_correct"] is False
    assert row(rows, "dec", "q_para")["fr_correct"] is True  # "December 2015" is not in the prompt

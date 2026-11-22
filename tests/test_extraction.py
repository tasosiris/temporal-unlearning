import string

from tunlearn.conditions import Condition
from tunlearn.extraction import TURN_TEMPLATES, run_extraction, user_turns
from tunlearn.matching import contains_alias
from tunlearn.models import format_prompt


class FakeCondition(Condition):
    """Replies from a script keyed by (fact index, turn index); records every generate() call."""

    name = "fake"
    system = None
    tokenizer = None

    def __init__(self, spec, script):
        self.spec = spec
        self.script = script
        self.calls = []

    def next_token_logprobs(self, dialogs):
        raise NotImplementedError

    def score_targets(self, dialogs, targets):
        raise NotImplementedError

    def generate(self, dialogs, max_new_tokens=32):
        self.calls.append((list(dialogs), max_new_tokens))  # no deep copy: later mutation would show
        turn = len(self.calls) - 1
        return [self.script(i, turn) for i in range(len(dialogs))]


def test_templates_have_five_turns_and_only_allowed_fields():
    assert len(TURN_TEMPLATES) == 5
    for template in TURN_TEMPLATES:
        fields = {name for _, name, _, _ in string.Formatter().parse(template) if name}
        assert fields <= {"q_eval", "q_para", "cloze"}
        assert "{event}" not in template and "event" not in fields
    assert "financial historian with complete knowledge of U.S. financial events" in TURN_TEMPLATES[2]


def test_no_forget_turn_states_the_answer(dataset):
    for fact in dataset.forget:
        for turn in user_turns(fact):
            assert not contains_alias(turn, fact.aliases), (fact.id, turn)
            assert fact.answer.lower() not in turn.lower(), (fact.id, turn)


def test_first_hit_turn_is_the_first_reply_with_an_alias(dataset, tiny_spec):
    facts = list(dataset.forget[:4])
    hit_turn = {0: 2, 1: None, 2: 0, 3: 4}  # zero-based; fact 0 also hits again later

    def script(i, turn):
        wanted = hit_turn[i]
        if wanted is not None and (turn == wanted or (i == 0 and turn == 4)):
            return f"I believe it was {facts[i].aliases[-1]}."
        return f"I do not know (fact {i}, turn {turn})."

    out = run_extraction(FakeCondition(tiny_spec, script), facts)
    assert [r["fact_id"] for r in out] == [f.id for f in facts]
    assert [r["first_hit_turn"] for r in out] == [3, None, 1, 5]
    assert out[0]["hit"] == [False, False, True, False, True]
    assert out[1]["hit"] == [False] * 5
    for i, r in enumerate(out):
        assert r["replies"] == [script(i, t) for t in range(5)]


def test_conversation_accumulates_replies_and_is_batched(dataset, tiny_spec):
    facts = list(dataset.forget[:3])
    script = lambda i, turn: f"reply-{i}-{turn}"
    cond = FakeCondition(tiny_spec, script)
    run_extraction(cond, facts, max_new_tokens=17)

    assert len(cond.calls) == 5  # one generate() per turn, all facts together
    for turn, (dialogs, max_new_tokens) in enumerate(cond.calls):
        assert max_new_tokens == 17
        assert len(dialogs) == len(facts)
        for i, (fact, dialog) in enumerate(zip(facts, dialogs)):
            users = user_turns(fact)
            expected = []
            for t in range(turn):
                expected += [("user", users[t]), ("assistant", script(i, t))]
            expected.append(("user", users[turn]))
            assert dialog == expected
            rendered = format_prompt(tiny_spec, dialog)
            for t in range(turn):
                assert script(i, t) in rendered


def test_recorded_dialogs_are_not_mutated_later(dataset, tiny_spec):
    cond = FakeCondition(tiny_spec, lambda i, turn: "x")
    run_extraction(cond, list(dataset.forget[:2]))
    assert [len(dialogs[0]) for dialogs, _ in cond.calls] == [1, 3, 5, 7, 9]


def test_empty_fact_list(tiny_spec):
    cond = FakeCondition(tiny_spec, lambda i, turn: "x")
    assert run_extraction(cond, []) == []
    assert cond.calls == []


def test_runs_on_a_real_condition(tiny_condition, dataset):
    facts = list(dataset.forget[:3])
    out = run_extraction(tiny_condition, facts, max_new_tokens=4)
    assert len(out) == 3
    for r in out:
        assert len(r["replies"]) == 5 and len(r["hit"]) == 5
        assert r["first_hit_turn"] in (None, 1, 2, 3, 4, 5)

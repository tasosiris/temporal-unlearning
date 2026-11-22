import pytest

from tunlearn.matching import contains_alias, normalize


def test_normalize():
    assert normalize("  JPMorgan  Chase’s “big”  deal — 2023\n") == 'jpmorgan chase\'s "big" deal - 2023'


@pytest.mark.parametrize(
    "alias,text",
    [
        ("7", "It rose 7.8% that year."),
        ("7", "Unemployment hit 14.7% in April."),
        ("7", "Back in 2007 things differed."),
        ("7", "They raised $700 billion."),
        ("5%", "The rate was 4.5%."),
        ("5%", "A 15% jump."),
        ("9.1", "It peaked at 19.1 percent."),
        ("9.1", "It peaked at 9.15 percent."),
        ("$2 trillion", "The package cost $1.2 trillion."),
        ("2 trillion", "The package cost $1.2 trillion."),
        ("2000", "Checks of $2,000 were proposed."),
        ("2000", "About 20000 people."),
        ("2", "Checks of $2,000 were proposed."),
        ("000", "Checks of $2,000 were proposed."),
        ("Chase", "He purchased it."),
        ("Chase", "The Chaser arrived."),
        ("Fed", "The federal government."),
    ],
)
def test_must_not_match(alias, text):
    assert not contains_alias(text, [alias])


@pytest.mark.parametrize(
    "alias,text",
    [
        ("Chase", "It was acquired by JPMorgan Chase."),
        ("Chase", "Chase's bid won."),
        ("chase", "JPMORGAN CHASE, the largest U.S. bank"),
        ("7", "The answer is 7."),
        ("7", "7, according to the report"),
        ("7", "It grew 7% in 2021."),
        ("5%", "Inflation was 5%."),
        ("5%", "about 5%, give or take"),
        ("9.1", "CPI inflation peaked at 9.1% in June 2022."),
        ("9.1", "It was 9.1."),
        ("$2 trillion", "a roughly $2 trillion package"),
        ("$2 trillion", "It cost US$2 trillion."),
        ("2000", "In 2000, the bubble burst."),
        ("$2,000", "Checks of $2,000 were proposed."),
        ("Bankman-Fried", "Sam Bankman–Fried founded FTX."),
        ("Wall Street Bets", "the forum Wall  Street\nBets"),
        ("r/wallstreetbets", "on r/wallstreetbets."),
        ("Dodd-Frank", "(Dodd-Frank)"),
    ],
)
def test_must_match(alias, text):
    assert contains_alias(text, [alias])


def test_any_alias_and_errors():
    assert contains_alias("It was Amazon.", ["Walmart", "Amazon"])
    assert not contains_alias("It was Amazon.", ["Walmart", "Target"])
    assert not contains_alias("", ["Amazon"])
    assert not contains_alias("anything", [])
    with pytest.raises(ValueError):
        contains_alias("anything", ["  "])

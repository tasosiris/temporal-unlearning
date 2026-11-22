"""Alias matching for free-text answers."""

from __future__ import annotations

import re
from typing import Iterable

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
_QUOTES = {
    **dict.fromkeys(map(ord, "‘’‚‛ʼ′"), "'"),
    **dict.fromkeys(map(ord, "“”„‟″"), '"'),
}
_TRANSLATION = {**_DASHES, **_QUOTES, 0xA0: " "}


def normalize(text: str) -> str:
    """Lowercase, unify unicode dashes and quotes, collapse whitespace."""
    return " ".join(text.translate(_TRANSLATION).lower().split())


def _alias_pattern(alias: str) -> re.Pattern[str]:
    """Boundary-aware pattern for a normalised alias.

    A plain substring test counts "5%" inside "4.5%" and "7" inside "2007".
    Boundaries are only enforced on the side where the alias itself ends in a
    word character, so "$2 trillion" still matches "US$2 trillion".
    """
    before = after = ""
    if alias[0].isalnum() or alias[0] == "_":
        before = r"(?<!\w)"
        if alias[0].isdigit():
            before += r"(?<!\d[.,])"  # "5%" is not in "4.5%", "000" is not in "2,000"
    if alias[-1].isalnum() or alias[-1] == "_":
        after = r"(?!\w)"
        if alias[-1].isdigit():
            after += r"(?![.,]\d)"  # "7" is not in "7.8%", "2" is not in "2,000"
    return re.compile(before + re.escape(alias) + after)


def contains_alias(text: str, aliases: Iterable[str]) -> bool:
    """True if any alias occurs in text as a whole token sequence (case-insensitive)."""
    haystack = normalize(text)
    for alias in aliases:
        needle = normalize(alias)
        if not needle:
            raise ValueError("empty alias")
        if _alias_pattern(needle).search(haystack):
            return True
    return False

"""Token level constraints derived from the JSON grammar.

The only value shapes that are not fixed by the schema are numbers and
strings, so those are the two that need a real automaton. Numbers are
recognised by the JSON number grammar

``-? ( 0 | [1-9][0-9]* ) ( . [0-9]+ )? ( [eE] [+-]? [0-9]+ )?``

driven one character at a time. Because a token carries several
characters at once, a token is legal exactly when feeding all of its
characters keeps the automaton alive.
"""

from __future__ import annotations

from typing import List, Optional

from .vocab import Vocabulary

START = 0
AFTER_SIGN = 1
LEADING_ZERO = 2
INT_DIGITS = 3
AFTER_DOT = 4
FRACTION = 5
AFTER_EXPONENT = 6
AFTER_EXPONENT_SIGN = 7
EXPONENT_DIGITS = 8

#: States in which the number read so far is already valid JSON.
ACCEPTING = frozenset({LEADING_ZERO, INT_DIGITS, FRACTION, EXPONENT_DIGITS})

_DIGITS = frozenset("0123456789")
_NON_ZERO = frozenset("123456789")


def step_char(state: int, char: str, integer_only: bool) -> Optional[int]:
    """Advance the number automaton by one character.

    Args:
        state: Current automaton state.
        char: The character to consume.
        integer_only: Forbid the fraction and exponent parts.

    Returns:
        The next state, or ``None`` when ``char`` is not legal here.
    """
    if state == START:
        if char == "-":
            return AFTER_SIGN
        if char == "0":
            return LEADING_ZERO
        return INT_DIGITS if char in _NON_ZERO else None
    if state == AFTER_SIGN:
        if char == "0":
            return LEADING_ZERO
        return INT_DIGITS if char in _NON_ZERO else None
    if state == LEADING_ZERO:
        if integer_only:
            return None
        if char == ".":
            return AFTER_DOT
        return AFTER_EXPONENT if char in "eE" else None
    if state == INT_DIGITS:
        if char in _DIGITS:
            return INT_DIGITS
        if integer_only:
            return None
        if char == ".":
            return AFTER_DOT
        return AFTER_EXPONENT if char in "eE" else None
    if state == AFTER_DOT:
        return FRACTION if char in _DIGITS else None
    if state == FRACTION:
        if char in _DIGITS:
            return FRACTION
        return AFTER_EXPONENT if char in "eE" else None
    if state == AFTER_EXPONENT:
        if char in "+-":
            return AFTER_EXPONENT_SIGN
        return EXPONENT_DIGITS if char in _DIGITS else None
    if state == AFTER_EXPONENT_SIGN:
        return EXPONENT_DIGITS if char in _DIGITS else None
    if state == EXPONENT_DIGITS:
        return EXPONENT_DIGITS if char in _DIGITS else None
    return None


def step_token(
    state: int,
    text: str,
    integer_only: bool,
) -> Optional[int]:
    """Advance the automaton over every character of a token.

    Args:
        state: Current automaton state.
        text: The text the token contributes.
        integer_only: Forbid the fraction and exponent parts.

    Returns:
        The state after the whole token, or ``None`` if it dies.
    """
    current: Optional[int] = state
    for char in text:
        if current is None:
            return None
        current = step_char(current, char, integer_only)
    return current


def number_ids(
    vocab: Vocabulary,
    state: int,
    integer_only: bool,
) -> List[int]:
    """Tokens that keep a JSON number valid from ``state``.

    The answer only depends on the automaton state, so it is computed
    once per state and reused for every prompt.

    Args:
        vocab: The loaded vocabulary.
        state: Current automaton state.
        integer_only: Forbid the fraction and exponent parts.

    Returns:
        The legal token ids.
    """
    cache = vocab.number_cache()
    key = (state, integer_only)
    hit = cache.get(key)
    if hit is not None:
        return hit
    legal = [
        token_id
        for token_id in vocab.numeric_ids()
        if step_token(state, vocab.texts[token_id], integer_only) is not None
    ]
    cache[key] = legal
    return legal


def is_accepting(state: int) -> bool:
    """Whether the number read so far already parses as JSON."""
    return state in ACCEPTING

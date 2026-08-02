"""Constrained decoding primitives.

The decoder owns the growing token sequence and offers four ways to
extend it:

``force``        emit text the schema already determines,
``choose``       pick one string out of a closed set,
``read_string``  read a quoted string the model is free to write,
``read_number``  read a JSON number the model is free to write.

Only the last three consult the model. Everything the grammar fixes is
emitted without a forward pass, which is where most of the speed comes
from.

The masking itself is the textbook operation: build the logits, set
every illegal position to negative infinity, then take the argmax. A
token that would break the JSON structure or the declared type simply
cannot be selected, so the output is valid by construction rather than
by luck.
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from .constraints import START, is_accepting, number_ids, step_token
from .errors import DecodeError
from .trace import GenerationTrace
from .vocab import Vocabulary


class ConstrainedDecoder(BaseModel):
    """Grows a token sequence that can only spell legal JSON."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        protected_namespaces=(),
    )

    llm: Any
    vocab: Vocabulary
    max_value_tokens: int = 32
    trace: Optional[GenerationTrace] = None
    input_ids: List[int] = Field(default_factory=list)
    produced: bytearray = Field(default_factory=bytearray)
    forward_passes: int = 0

    _string_choice: Optional[Any] = PrivateAttr(default=None)

    def start(self, prompt_ids: Sequence[int]) -> None:
        """Reset the decoder and seed it with the prompt.

        Args:
            prompt_ids: Token ids of the fully rendered prompt.
        """
        self.input_ids = list(prompt_ids)
        self.produced = bytearray()

    @property
    def text(self) -> str:
        """Everything generated so far, as text."""
        return self.produced.decode("utf-8", errors="replace")

    def _logits(self) -> Any:
        """Ask the model for the next token distribution."""
        try:
            raw = self.llm.get_logits_from_input_ids(list(self.input_ids))
        except Exception as exc:  # noqa: BLE001
            raise DecodeError(f"the model failed to answer: {exc}") from exc
        array = np.asarray(raw, dtype=np.float64)
        if array.ndim > 1:
            array = array.reshape(-1, array.shape[-1])[-1]
        if array.size == 0:
            raise DecodeError("the model returned an empty logit vector")
        self.forward_passes += 1
        return array

    def _pick(self, allowed: Any, kind: str) -> int:
        """Mask the logits and return the best legal token.

        Args:
            allowed: Token ids the grammar accepts right now.
            kind: Label used in the trace.

        Returns:
            The selected token id.

        Raises:
            DecodeError: No legal token exists.
        """
        index = np.asarray(allowed, dtype=np.int64).reshape(-1)
        if index.size == 0:
            raise DecodeError(f"no legal token while reading a {kind}")
        logits = self._logits()
        index = index[index < logits.shape[0]]
        if index.size == 0:
            raise DecodeError(
                "the vocabulary and the model disagree on their size "
                f"while reading a {kind}"
            )
        masked = np.full(logits.shape, -np.inf, dtype=np.float64)
        masked[index] = logits[index]
        chosen = int(np.argmax(masked))
        self._commit(chosen, kind, int(index.size), forced=False)
        return chosen

    def _commit(
        self,
        token_id: int,
        kind: str,
        allowed: int,
        forced: bool,
    ) -> None:
        """Append one token to the sequence and to the trace."""
        self.input_ids.append(token_id)
        self.produced += self.vocab.blobs[token_id]
        if self.trace is not None:
            self.trace.add(
                token_id=token_id,
                text=self.vocab.texts[token_id],
                kind=kind,
                allowed=allowed,
                forced=forced,
            )

    def force(self, text: str) -> None:
        """Emit text the schema already determines.

        No forward pass is needed: the tokens are found by taking the
        greediest vocabulary match at each position.

        Args:
            text: The exact text to append.

        Raises:
            DecodeError: The vocabulary cannot spell ``text``.
        """
        rest = text
        while rest:
            token_id = self.vocab.longest_prefix_id(rest)
            if token_id is None:
                raise DecodeError(
                    f"the vocabulary cannot spell {rest[:16]!r}"
                )
            self._commit(token_id, "literal", 1, forced=True)
            rest = rest[len(self.vocab.texts[token_id]):]

    def choose(self, options: Sequence[str]) -> str:
        """Let the model pick one string out of a closed set.

        The options must be prefix free, which callers guarantee by
        quoting them, so a completed match is never ambiguous.

        Args:
            options: The candidate strings.

        Returns:
            The option the model selected.

        Raises:
            DecodeError: The set is empty or decoding runs away.
        """
        if not options:
            raise DecodeError("no option to choose from")
        matched = ""
        for _ in range(self.max_value_tokens * 2):
            if matched in options:
                return matched
            allowed: List[int] = []
            for option in options:
                if option.startswith(matched):
                    allowed.extend(
                        self.vocab.prefix_ids(option[len(matched):])
                    )
            token = self._pick(sorted(set(allowed)), "choice")
            matched += self.vocab.texts[token]
        raise DecodeError(f"could not settle on one of {list(options)!r}")

    def _string_ids(self) -> Any:
        """Token ids legal inside a string, plus the closing quote."""
        if self._string_choice is None:
            body = list(self.vocab.string_body_ids())
            quote = self.vocab.by_text.get('"')
            if quote is None:
                raise DecodeError(
                    "the vocabulary has no token for a double quote"
                )
            body.append(quote)
            self._string_choice = np.asarray(
                sorted(set(body)), dtype=np.int64
            )
        return self._string_choice

    def read_string(self) -> str:
        """Read a free form JSON string, quotes included.

        Returns:
            The decoded string value, without its quotes.
        """
        self.force('"')
        quote = self.vocab.by_text['"']
        body = bytearray()
        for _ in range(self.max_value_tokens):
            token = self._pick(self._string_ids(), "string")
            if token == quote:
                return body.decode("utf-8", errors="replace")
            body += self.vocab.blobs[token]
        self.force('"')
        return body.decode("utf-8", errors="replace")

    def read_number(
        self,
        integer_only: bool,
        follows: Sequence[str],
    ) -> Tuple[Union[int, float], str]:
        """Read a JSON number, then emit the text that follows it.

        The model signals the end of the number by choosing the first
        token of one of ``follows``. Those all start with a comma or a
        bracket, so they can never be mistaken for a digit, and their
        first characters differ, so the choice is unambiguous.

        Args:
            integer_only: Forbid the fraction and exponent parts.
            follows: The literal texts that may come after the value.

        Returns:
            The parsed number and the terminator that was emitted.

        Raises:
            DecodeError: Decoding cannot produce a valid number.
        """
        if not follows:
            raise DecodeError("a number needs at least one terminator")
        stops: Dict[int, str] = {}
        for follow in follows:
            for token_id in self.vocab.prefix_ids(follow):
                stops.setdefault(token_id, follow)
        state = START
        digits = ""
        for _ in range(self.max_value_tokens):
            legal = list(number_ids(self.vocab, state, integer_only))
            if is_accepting(state):
                legal.extend(stops)
            token = self._pick(sorted(set(legal)), "number")
            if token in stops:
                follow = stops[token]
                spelled = self.vocab.texts[token]
                self.force(follow[len(spelled):])
                return _parse_number(digits, integer_only), follow
            moved = step_token(state, self.vocab.texts[token], integer_only)
            if moved is None:
                raise DecodeError("the number automaton refused a token")
            state = moved
            digits += self.vocab.texts[token]
        if not is_accepting(state):
            self.force("0")
            digits += "0"
        self.force(follows[0])
        return _parse_number(digits, integer_only), follows[0]


def _parse_number(digits: str, integer_only: bool) -> Union[int, float]:
    """Turn the collected characters into a Python number."""
    if not digits:
        return 0 if integer_only else 0.0
    try:
        value = json.loads(digits)
    except json.JSONDecodeError as exc:
        raise DecodeError(
            f"produced an unreadable number {digits!r}"
        ) from exc
    if integer_only:
        return int(value)
    result = float(value)
    if not math.isfinite(result):
        # A huge exponent overflows to infinity, which JSON cannot
        # represent. Clamp to the largest finite double instead.
        return math.copysign(sys.float_info.max, result)
    return result

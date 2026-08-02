"""Vocabulary loading and token level lookup tables.

The constrained decoder reasons about the *text* each token produces,
so this module turns the vocabulary file into three views of the same
data:

* ``blobs``    the exact bytes a token contributes,
* ``texts``    those bytes as text, used for prefix matching,
* ``by_text``  the reverse map, used to look literals up in one step.

Byte level BPE vocabularies (Qwen, GPT-2, Llama) do not store raw
bytes: every byte is mapped to a printable code point first, which is
why a space appears as ``G`` with a dot above it. ``bytes_to_unicode``
rebuilds that mapping so the real bytes can be recovered.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, ConfigDict, PrivateAttr

from .errors import VocabError
from .io_utils import read_json

_SPECIAL_RE = re.compile(r"^<\|.+\|>$")

#: Characters a JSON number may be built from.
NUMERIC_BYTES = frozenset(b"0123456789+-.eE")

_QUOTE = 0x22
_BACKSLASH = 0x5C
_CONTROL_LIMIT = 0x20


def bytes_to_unicode() -> Dict[int, str]:
    """Map every byte to the printable code point BPE stores it as.

    Returns:
        A dictionary from byte value to single character string.
    """
    printable: List[int] = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    mapped = list(printable)
    spare = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            mapped.append(256 + spare)
            spare += 1
    return {b: chr(c) for b, c in zip(printable, mapped)}


_BYTE_DECODER: Dict[str, int] = {
    char: byte for byte, char in bytes_to_unicode().items()
}
_BYTE_ENCODER: Dict[int, str] = bytes_to_unicode()


def token_key_to_bytes(key: str) -> bytes:
    """Recover the raw bytes a vocabulary entry stands for.

    Falls back to a plain UTF-8 encoding when the vocabulary is not
    byte level, so ordinary word lists keep working.

    Args:
        key: The vocabulary entry as written in the file.

    Returns:
        The bytes the token contributes to the output.
    """
    try:
        return bytes(_BYTE_DECODER[char] for char in key)
    except KeyError:
        return key.encode("utf-8")


def text_to_token_alphabet(text: str) -> str:
    """Convert text into the alphabet vocabulary keys are written in.

    Args:
        text: Ordinary text.

    Returns:
        The byte level representation used by BPE vocabularies.
    """
    return "".join(_BYTE_ENCODER[byte] for byte in text.encode("utf-8"))


def _unwrap(document: object) -> object:
    """Dig the vocabulary out of the shapes seen in the wild."""
    if isinstance(document, dict):
        model = document.get("model")
        if isinstance(model, dict) and "vocab" in model:
            return model["vocab"]
        if "vocab" in document:
            return document["vocab"]
    return document


def _as_key_to_id(document: object, path: Path) -> Dict[str, int]:
    """Normalise any supported vocabulary layout to ``key -> id``."""
    document = _unwrap(document)
    if isinstance(document, list):
        return {str(key): index for index, key in enumerate(document)}
    if not isinstance(document, dict) or not document:
        raise VocabError(
            f"{path} does not contain a usable vocabulary; expected a "
            "mapping between tokens and ids"
        )
    values = list(document.values())
    if all(isinstance(value, int) for value in values):
        return {str(key): int(value) for key, value in document.items()}
    keys = list(document.keys())
    if all(str(key).lstrip("-").isdigit() for key in keys):
        return {str(value): int(key) for key, value in document.items()}
    raise VocabError(
        f"{path} maps neither tokens to ids nor ids to tokens"
    )


class Vocabulary(BaseModel):
    """Token tables derived from the model vocabulary file."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    blobs: List[bytes]
    texts: List[str]
    by_text: Dict[str, int]
    byte_ids: Dict[int, int]
    specials: Set[int]
    max_token_len: int

    _string_ids: Optional[List[int]] = PrivateAttr(default=None)
    _numeric_ids: Optional[List[int]] = PrivateAttr(default=None)
    _number_cache: Dict[Tuple[int, bool], List[int]] = PrivateAttr(
        default_factory=dict
    )

    @classmethod
    def from_file(cls, path: Path) -> "Vocabulary":
        """Build the tables from a vocabulary file.

        Args:
            path: Path returned by ``get_path_to_vocab_file``.

        Returns:
            A ready to use :class:`Vocabulary`.

        Raises:
            VocabError: The file cannot be understood.
        """
        key_to_id = _as_key_to_id(read_json(path), path)
        size = max(key_to_id.values()) + 1
        blobs: List[bytes] = [b""] * size
        texts: List[str] = [""] * size
        specials: Set[int] = set()
        by_text: Dict[str, int] = {}
        byte_ids: Dict[int, int] = {}
        for key, token_id in key_to_id.items():
            if token_id < 0 or token_id >= size:
                continue
            if _SPECIAL_RE.match(key):
                specials.add(token_id)
                blobs[token_id] = key.encode("utf-8")
                texts[token_id] = key
            else:
                raw = token_key_to_bytes(key)
                blobs[token_id] = raw
                texts[token_id] = raw.decode("utf-8", errors="replace")
            text = texts[token_id]
            if text and (text not in by_text or token_id < by_text[text]):
                by_text[text] = token_id
            blob = blobs[token_id]
            if len(blob) == 1 and token_id not in specials:
                byte_ids.setdefault(blob[0], token_id)
        longest = max((len(text) for text in texts), default=1)
        return cls(
            blobs=blobs,
            texts=texts,
            by_text=by_text,
            byte_ids=byte_ids,
            specials=specials,
            max_token_len=max(longest, 1),
        )

    @property
    def size(self) -> int:
        """Number of token ids the vocabulary covers."""
        return len(self.texts)

    def prefix_ids(self, rest: str) -> List[int]:
        """Tokens that spell a leading slice of ``rest``.

        Args:
            rest: The literal text still to be produced.

        Returns:
            Every token id whose text is a non empty prefix of
            ``rest``, shortest first.
        """
        found: List[int] = []
        limit = min(len(rest), self.max_token_len)
        for length in range(1, limit + 1):
            token_id = self.by_text.get(rest[:length])
            if token_id is not None:
                found.append(token_id)
        return found

    def longest_prefix_id(self, rest: str) -> Optional[int]:
        """The greediest token that still fits inside ``rest``."""
        found = self.prefix_ids(rest)
        return found[-1] if found else None

    def string_body_ids(self) -> List[int]:
        """Tokens that may appear inside a JSON string.

        A token is usable when it contains no quote, no backslash and
        no control byte, since those would end the string or make it
        invalid. The result is computed once and cached.
        """
        if self._string_ids is None:
            usable: List[int] = []
            for token_id, blob in enumerate(self.blobs):
                if not blob or token_id in self.specials:
                    continue
                if any(
                    byte == _QUOTE
                    or byte == _BACKSLASH
                    or byte < _CONTROL_LIMIT
                    for byte in blob
                ):
                    continue
                usable.append(token_id)
            self._string_ids = usable
        return self._string_ids

    def numeric_ids(self) -> List[int]:
        """Tokens built only from characters a JSON number may use."""
        if self._numeric_ids is None:
            usable = [
                token_id
                for token_id, blob in enumerate(self.blobs)
                if blob
                and token_id not in self.specials
                and all(byte in NUMERIC_BYTES for byte in blob)
            ]
            self._numeric_ids = usable
        return self._numeric_ids

    def number_cache(self) -> Dict[Tuple[int, bool], List[int]]:
        """Memo table for per state number constraints."""
        return self._number_cache

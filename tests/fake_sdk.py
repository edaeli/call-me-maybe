"""A deterministic stand in for the provided ``llm_sdk`` package.

The fake exposes the same public surface as ``Small_LLM_Model`` and is
driven by a target string: it scores every token by how well it
continues that target. Feeding it a target the schema forbids is how
the tests prove that the constraint, and not the model, is what makes
the output valid.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from src.tokenizer import SimpleTokenizer
from src.vocab import Vocabulary, bytes_to_unicode, text_to_token_alphabet

#: Multi character tokens, so the vocabulary is not purely byte level.
PIECES = [
    '{"', '":', '": ', '", ', '"}', '"name"', '"parameters"',
    "fn_", "add", "_numbers", "greet", "reverse", "_string", "to_",
    "uppercase", "is_", "even", "set_", "alarm", "sum_", "list",
    "create", "_user", "multiply", "profile", "values", "hour",
    "minute", "enabled", "text", "name", "age", "true", "false",
    "hello", "shrek", "john", "world", "Ada", "quiet please",
    " ", "  ", ", ", ": ", "42", "36", "17", "12", "265", "345",
    "1.5", "2.25", "10", "30", "7", "6", "2", "3", "4", "5",
]

SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]


def build_vocab_file(path: Path) -> Path:
    """Write a byte level vocabulary usable by the whole pipeline.

    Args:
        path: Destination file.

    Returns:
        The path that was written.
    """
    encoder = bytes_to_unicode()
    keys: List[str] = [encoder[byte] for byte in range(256)]
    for piece in PIECES:
        key = text_to_token_alphabet(piece)
        if key not in keys:
            keys.append(key)
    for special in SPECIALS:
        if special not in keys:
            keys.append(special)
    vocab: Dict[str, int] = {key: index for index, key in enumerate(keys)}
    path.write_text(json.dumps(vocab), encoding="utf-8")
    return path


class FakeModel:
    """Scores tokens by how well they continue ``target``."""

    def __init__(self, vocab_path: Path, target: str = "") -> None:
        """Load the vocabulary and remember the target text."""
        self.vocab_path = vocab_path
        self.target = target
        self.vocab = Vocabulary.from_file(vocab_path)
        self.calls = 0

    def get_path_to_vocab_file(self) -> str:
        """Return the vocabulary path, as the real SDK does."""
        return str(self.vocab_path)

    def encode(self, text: str) -> List[int]:
        """Tokenise text the same way the real tokenizer would."""
        return SimpleTokenizer(vocab=self.vocab).encode(text)

    def get_logits_from_input_ids(
        self,
        input_ids: List[int],
    ) -> List[float]:
        """Prefer tokens continuing the still unwritten target."""
        self.calls += 1
        produced = "".join(self.vocab.texts[i] for i in input_ids)
        matched = 0
        for length in range(len(self.target), -1, -1):
            if produced.endswith(self.target[:length]):
                matched = length
                break
        remaining = self.target[matched:]
        logits = [0.0] * self.vocab.size
        if not remaining:
            return logits
        for token_id, text in enumerate(self.vocab.texts):
            if text and remaining.startswith(text):
                logits[token_id] = 10.0 + len(text)
        return logits

"""A tokenizer built from the vocabulary file alone.

The SDK already exposes ``encode``, so this module is not needed to
make the project work. It exists because rebuilding the tokenizer from
nothing but ``get_path_to_vocab_file`` is one of the suggested bonuses,
and because it makes the pipeline independent from the SDK's own
tokenizer.

The strategy is greedy longest match over the surface text of every
token, with a byte level fallback so that any input, including text no
single token covers, can always be encoded.
"""

from __future__ import annotations

from typing import List, Sequence

from pydantic import BaseModel, ConfigDict

from .errors import VocabError
from .vocab import Vocabulary


class SimpleTokenizer(BaseModel):
    """Greedy longest match tokenizer over a :class:`Vocabulary`."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    vocab: Vocabulary

    def encode(self, text: str) -> List[int]:
        """Turn text into token ids.

        Args:
            text: The text to encode.

        Returns:
            The token ids spelling ``text``.

        Raises:
            VocabError: A byte of ``text`` has no token at all.
        """
        ids: List[int] = []
        position = 0
        while position < len(text):
            token_id = self.vocab.longest_prefix_id(text[position:])
            if token_id is not None:
                ids.append(token_id)
                position += len(self.vocab.texts[token_id])
                continue
            for byte in text[position].encode("utf-8"):
                fallback = self.vocab.byte_ids.get(byte)
                if fallback is None:
                    raise VocabError(
                        f"no token can spell byte {byte:#04x}"
                    )
                ids.append(fallback)
            position += 1
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Turn token ids back into text.

        Args:
            ids: The token ids to decode.

        Returns:
            The concatenated text, with undecodable bytes replaced.
        """
        blob = bytearray()
        for token_id in ids:
            if 0 <= token_id < len(self.vocab.blobs):
                blob += self.vocab.blobs[token_id]
        return blob.decode("utf-8", errors="replace")

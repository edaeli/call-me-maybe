"""Loading of the ``llm_sdk`` package supplied with the subject.

The project only ever touches the public surface of the SDK:
``get_logits_from_input_ids``, ``get_path_to_vocab_file`` and, unless
the bundled tokenizer is used instead, ``encode``.
"""

from __future__ import annotations

import importlib
from typing import Any, List, Optional, Protocol, runtime_checkable

from .errors import SdkError


@runtime_checkable
class SupportsLlm(Protocol):
    """The subset of the SDK this project depends on."""

    def get_logits_from_input_ids(
        self,
        input_ids: List[int],
    ) -> List[float]:
        """Return the next token logits for ``input_ids``."""

    def get_path_to_vocab_file(self) -> str:
        """Return the path of the vocabulary file."""


def load_model(model_name: str) -> Any:
    """Import ``llm_sdk`` and instantiate the small model.

    The constructor signature is not pinned by the subject, so the
    known spellings are tried in turn before giving up.

    Args:
        model_name: Identifier such as ``Qwen/Qwen3-0.6B``.

    Returns:
        A live model object.

    Raises:
        SdkError: The package is missing or the model cannot start.
    """
    try:
        module = importlib.import_module("llm_sdk")
    except ImportError as exc:
        raise SdkError(
            "the llm_sdk package cannot be imported; copy the folder "
            "shipped with the subject next to src/ and try again"
        ) from exc
    factory = getattr(module, "Small_LLM_Model", None)
    if factory is None:
        where = getattr(module, "__file__", None) or "llm_sdk/"
        raise SdkError(
            "llm_sdk does not expose Small_LLM_Model; the folder at "
            f"{where} still looks like the placeholder. Copy the "
            "package shipped with the subject into llm_sdk/ and run "
            "the command again"
        )
    last: Optional[Exception] = None
    for keywords in (
        {"model_name": model_name},
        {"model": model_name},
        {"name": model_name},
        {},
    ):
        try:
            return factory(**keywords)
        except TypeError as exc:
            last = exc
        except Exception as exc:  # noqa: BLE001
            raise SdkError(f"could not start the model: {exc}") from exc
    try:
        return factory(model_name)
    except Exception as exc:  # noqa: BLE001
        raise SdkError(
            f"could not start the model: {exc}; last attempt without "
            f"arguments failed with {last}"
        ) from exc

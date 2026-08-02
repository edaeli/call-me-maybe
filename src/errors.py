"""Exception hierarchy used across the project.

Every failure mode is represented by a dedicated exception so the
command line layer can turn it into a readable message instead of a
traceback.
"""


class CallMeMaybeError(Exception):
    """Base class for every error raised by this project."""


class InputError(CallMeMaybeError):
    """An input file is missing, unreadable or malformed."""


class VocabError(CallMeMaybeError):
    """The vocabulary file cannot be parsed or understood."""


class SdkError(CallMeMaybeError):
    """The ``llm_sdk`` package is missing or cannot be used."""


class DecodeError(CallMeMaybeError):
    """Constrained decoding reached a state with no legal token."""

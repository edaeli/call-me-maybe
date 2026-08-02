"""Shared fixtures.

The project root is put on ``sys.path`` so ``import src`` works when
pytest is started from anywhere.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import FunctionDefinition  # noqa: E402
from src.vocab import Vocabulary  # noqa: E402
from tests.fake_sdk import build_vocab_file  # noqa: E402


@pytest.fixture(scope="session")
def vocab_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A byte level vocabulary file shared by every test."""
    folder = tmp_path_factory.mktemp("vocab")
    return build_vocab_file(folder / "vocab.json")


@pytest.fixture(scope="session")
def vocab(vocab_path: Path) -> Vocabulary:
    """The loaded vocabulary."""
    return Vocabulary.from_file(vocab_path)


@pytest.fixture()
def functions() -> List[FunctionDefinition]:
    """A small catalogue covering every supported type."""
    return [
        FunctionDefinition.model_validate(
            {
                "name": "fn_add_numbers",
                "description": "Add two numbers.",
                "parameters": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                },
            }
        ),
        FunctionDefinition.model_validate(
            {
                "name": "fn_greet",
                "description": "Greet somebody.",
                "parameters": {"name": {"type": "string"}},
            }
        ),
        FunctionDefinition.model_validate(
            {
                "name": "fn_is_even",
                "description": "Check whether a number is even.",
                "parameters": {"n": {"type": "integer"}},
            }
        ),
        FunctionDefinition.model_validate(
            {
                "name": "fn_set_alarm",
                "description": "Set an alarm.",
                "parameters": {
                    "hour": {"type": "integer"},
                    "enabled": {"type": "boolean"},
                },
            }
        ),
        FunctionDefinition.model_validate(
            {
                "name": "fn_sum_list",
                "description": "Sum a list of numbers.",
                "parameters": {
                    "values": {
                        "type": "array",
                        "items": {"type": "number"},
                    }
                },
            }
        ),
        FunctionDefinition.model_validate(
            {
                "name": "fn_create_user",
                "description": "Create a user.",
                "parameters": {
                    "profile": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "age": {"type": "integer"},
                        },
                    }
                },
            }
        ),
    ]

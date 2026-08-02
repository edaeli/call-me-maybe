"""End to end tests of the schema walk.

Each test hands the fake model a target string and checks what comes
out. The interesting cases are the ones where the target is illegal:
the constraint, not the model, has to save the output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List

from src.engine import Engine
from src.models import FunctionDefinition
from src.vocab import Vocabulary
from tests.fake_sdk import FakeModel


def _engine(
    vocab_path: Path,
    functions: List[FunctionDefinition],
    target: str,
) -> Engine:
    """Build an engine wired to a fake model chasing ``target``."""
    model = FakeModel(vocab_path, target)
    return Engine(
        llm=model,
        vocab=Vocabulary.from_file(vocab_path),
        functions=functions,
    )


def test_reproduces_a_legal_target(
    vocab_path: Path,
    functions: List[FunctionDefinition],
) -> None:
    """A schema valid target comes back unchanged."""
    target = '{"name": "fn_greet", "parameters": {"name": "shrek"}}'
    outcome = _engine(vocab_path, functions, target).run_one("Greet shrek")
    assert not outcome.recovered
    assert outcome.call.name == "fn_greet"
    assert outcome.call.parameters == {"name": "shrek"}


def test_numbers_are_floats_and_integers_are_ints(
    vocab_path: Path,
    functions: List[FunctionDefinition],
) -> None:
    """Declared types decide the Python type of the value."""
    target = '{"name": "fn_add_numbers", "parameters": {"a": 2, "b": 3}}'
    outcome = _engine(vocab_path, functions, target).run_one("2 plus 3")
    assert outcome.call.parameters == {"a": 2.0, "b": 3.0}
    assert isinstance(outcome.call.parameters["a"], float)

    target = '{"name": "fn_is_even", "parameters": {"n": 42}}'
    outcome = _engine(vocab_path, functions, target).run_one("42 even?")
    assert outcome.call.parameters == {"n": 42}
    assert isinstance(outcome.call.parameters["n"], int)


def test_unknown_function_is_impossible(
    vocab_path: Path,
    functions: List[FunctionDefinition],
) -> None:
    """A model asking for a missing function still lands on a real one."""
    target = '{"name": "fn_does_not_exist", "parameters": {}}'
    outcome = _engine(vocab_path, functions, target).run_one("nonsense")
    assert outcome.call.name in {f.name for f in functions}


def test_a_string_cannot_leak_into_an_integer(
    vocab_path: Path,
    functions: List[FunctionDefinition],
) -> None:
    """The type constraint beats the model's preference."""
    target = '{"name": "fn_is_even", "parameters": {"n": "abc"}}'
    outcome = _engine(vocab_path, functions, target).run_one("is abc even")
    assert isinstance(outcome.call.parameters["n"], int)


def test_boolean_values(
    vocab_path: Path,
    functions: List[FunctionDefinition],
) -> None:
    """Booleans are decoded as real booleans."""
    target = (
        '{"name": "fn_set_alarm", "parameters": '
        '{"hour": 7, "enabled": true}}'
    )
    outcome = _engine(vocab_path, functions, target).run_one("alarm at 7")
    assert outcome.call.parameters == {"hour": 7, "enabled": True}


def test_nested_array(
    vocab_path: Path,
    functions: List[FunctionDefinition],
) -> None:
    """Arrays of numbers are decoded element by element."""
    target = (
        '{"name": "fn_sum_list", "parameters": {"values": [ 2, 3, 4]}}'
    )
    outcome = _engine(vocab_path, functions, target).run_one("sum 2 3 4")
    assert outcome.call.parameters == {"values": [2.0, 3.0, 4.0]}


def test_empty_array(
    vocab_path: Path,
    functions: List[FunctionDefinition],
) -> None:
    """The empty list is reachable thanks to the ``[]`` option."""
    target = '{"name": "fn_sum_list", "parameters": {"values": []}}'
    outcome = _engine(vocab_path, functions, target).run_one("sum nothing")
    assert outcome.call.parameters == {"values": []}


def test_nested_object(
    vocab_path: Path,
    functions: List[FunctionDefinition],
) -> None:
    """Objects keep their declared keys and types."""
    target = (
        '{"name": "fn_create_user", "parameters": '
        '{"profile": {"name": "Ada", "age": 36}}}'
    )
    outcome = _engine(vocab_path, functions, target).run_one("Ada is 36")
    assert outcome.call.parameters == {
        "profile": {"name": "Ada", "age": 36}
    }


def test_every_target_produces_valid_json(
    vocab_path: Path,
    functions: List[FunctionDefinition],
) -> None:
    """Even hostile targets cannot break the JSON structure."""
    hostile = [
        "",
        "not json at all",
        '{"name": ',
        '{"name": "fn_greet", "parameters": {"name": "un"',
        '}}}}}}',
        '{"name": "fn_greet", "parameters": {"name": "a\\"b"}}',
        '{"name": "fn_add_numbers", "parameters": {"a": ---, "b": .}}',
    ]
    for target in hostile:
        outcome = _engine(vocab_path, functions, target).run_one("x")
        payload: Any = outcome.call.model_dump()
        assert set(payload) == {"prompt", "name", "parameters"}
        json.loads(json.dumps(payload))
        assert outcome.call.name in {f.name for f in functions}


def test_recovery_when_the_model_explodes(
    vocab_path: Path,
    functions: List[FunctionDefinition],
) -> None:
    """A broken model yields a schema valid fallback, not a crash."""

    class Broken(FakeModel):
        """A model that always fails."""

        def get_logits_from_input_ids(
            self,
            input_ids: List[int],
        ) -> List[float]:
            """Fail on purpose."""
            raise RuntimeError("boom")

    engine = Engine(
        llm=Broken(vocab_path, ""),
        vocab=Vocabulary.from_file(vocab_path),
        functions=functions,
    )
    outcome = engine.run_one("anything")
    assert outcome.recovered
    assert "boom" in outcome.reason
    assert outcome.call.name == functions[0].name
    assert set(outcome.call.parameters) == set(functions[0].parameters)

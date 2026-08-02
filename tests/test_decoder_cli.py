"""Tests for the decoder primitives and the command line layer."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.cli import main
from src.decoder import ConstrainedDecoder
from src.errors import DecodeError
from src.trace import GenerationTrace
from src.vocab import Vocabulary
from tests.fake_sdk import FakeModel


def _decoder(
    vocab_path: Path,
    target: str,
    trace: bool = False,
) -> ConstrainedDecoder:
    """Build a decoder wired to a fake model chasing ``target``."""
    return ConstrainedDecoder(
        llm=FakeModel(vocab_path, target),
        vocab=Vocabulary.from_file(vocab_path),
        trace=GenerationTrace() if trace else None,
    )


def test_force_emits_exact_text(vocab_path: Path) -> None:
    """Forced text appears verbatim and costs no forward pass."""
    decoder = _decoder(vocab_path, "")
    decoder.start([])
    decoder.force('{"name": ')
    assert decoder.text == '{"name": '
    assert decoder.forward_passes == 0


def test_choose_follows_the_model(vocab_path: Path) -> None:
    """Among legal options the model's favourite wins."""
    decoder = _decoder(vocab_path, '"fn_greet"')
    decoder.start([])
    assert decoder.choose(['"fn_greet"', '"fn_add_numbers"']) == '"fn_greet"'


def test_choose_cannot_leave_the_option_set(vocab_path: Path) -> None:
    """A model wanting something else still returns a legal option."""
    decoder = _decoder(vocab_path, '"fn_unknown"')
    decoder.start([])
    chosen = decoder.choose(['"fn_greet"', '"fn_add_numbers"'])
    assert chosen in {'"fn_greet"', '"fn_add_numbers"'}


def test_choose_rejects_an_empty_set(vocab_path: Path) -> None:
    """Nothing to choose from is an error, not a silent pass."""
    decoder = _decoder(vocab_path, "")
    decoder.start([])
    with pytest.raises(DecodeError):
        decoder.choose([])


def test_read_string_stops_at_the_quote(vocab_path: Path) -> None:
    """The closing quote ends the value and is emitted."""
    decoder = _decoder(vocab_path, '"shrek", rest')
    decoder.start([])
    assert decoder.read_string() == "shrek"
    assert decoder.text == '"shrek"'


def test_read_string_is_bounded(vocab_path: Path) -> None:
    """A model that never closes the string is cut off cleanly."""
    decoder = _decoder(vocab_path, '"' + "a" * 200)
    decoder.start([])
    decoder.max_value_tokens = 8
    decoder.read_string()
    assert decoder.text.endswith('"')
    json.loads(decoder.text)


def test_read_number_emits_its_terminator(vocab_path: Path) -> None:
    """The chosen terminator is written out in full."""
    decoder = _decoder(vocab_path, "42}")
    decoder.start([])
    value, follow = decoder.read_number(True, ["}"])
    assert value == 42
    assert follow == "}"
    assert decoder.text == "42}"


def test_read_number_picks_between_terminators(vocab_path: Path) -> None:
    """With several possible terminators the model decides."""
    decoder = _decoder(vocab_path, "3, ")
    decoder.start([])
    value, follow = decoder.read_number(False, ["]", ", "])
    assert value == 3.0
    assert follow == ", "


def test_trace_counts_forward_passes(vocab_path: Path) -> None:
    """Forced tokens are recorded but not counted as model calls."""
    decoder = _decoder(vocab_path, '"shrek"', trace=True)
    decoder.start([])
    decoder.force('{"name": ')
    decoder.read_string()
    assert decoder.trace is not None
    assert decoder.trace.model_calls == decoder.forward_passes
    assert len(decoder.trace.steps) > decoder.trace.model_calls
    assert "forward passes" in decoder.trace.render()


def _write_inputs(folder: Path) -> Dict[str, Path]:
    """Create a minimal pair of input files."""
    functions = folder / "functions.json"
    functions.write_text(
        json.dumps(
            [
                {
                    "name": "fn_greet",
                    "description": "Greet somebody.",
                    "parameters": {"name": {"type": "string"}},
                }
            ]
        ),
        encoding="utf-8",
    )
    prompts = folder / "prompts.json"
    prompts.write_text(
        json.dumps([{"prompt": "Greet shrek"}, {"prompt": "Greet john"}]),
        encoding="utf-8",
    )
    return {"functions": functions, "prompts": prompts}


def test_cli_writes_a_valid_result_file(
    tmp_path: Path,
    vocab_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full run produces exactly the documented output shape."""
    files = _write_inputs(tmp_path)
    target = '{"name": "fn_greet", "parameters": {"name": "shrek"}}'
    monkeypatch.setattr(
        "src.cli.load_model",
        lambda name: FakeModel(vocab_path, target),
    )
    output = tmp_path / "out" / "results.json"
    status = main(
        [
            "--functions_definition",
            str(files["functions"]),
            "--input",
            str(files["prompts"]),
            "--output",
            str(output),
        ]
    )
    assert status == 0
    payload: List[Dict[str, Any]] = json.loads(
        output.read_text(encoding="utf-8")
    )
    assert len(payload) == 2
    for entry in payload:
        assert set(entry) == {"prompt", "name", "parameters"}
        assert entry["name"] == "fn_greet"
        assert isinstance(entry["parameters"]["name"], str)
    assert payload[0]["prompt"] == "Greet shrek"


def test_cli_limit_and_trace(
    tmp_path: Path,
    vocab_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--limit`` shortens the run and ``--trace`` prints the steps."""
    files = _write_inputs(tmp_path)
    target = '{"name": "fn_greet", "parameters": {"name": "john"}}'
    monkeypatch.setattr(
        "src.cli.load_model",
        lambda name: FakeModel(vocab_path, target),
    )
    output = tmp_path / "results.json"
    status = main(
        [
            "--functions_definition",
            str(files["functions"]),
            "--input",
            str(files["prompts"]),
            "--output",
            str(output),
            "--limit",
            "1",
            "--trace",
        ]
    )
    assert status == 0
    assert len(json.loads(output.read_text(encoding="utf-8"))) == 1
    printed = capsys.readouterr().out
    assert "forward passes" in printed
    assert "valid JSON        : 1/1" in printed


def test_cli_reports_a_missing_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A missing input exits with status 1 and a readable message."""
    status = main(
        [
            "--functions_definition",
            str(tmp_path / "nope.json"),
            "--input",
            str(tmp_path / "nope.json"),
            "--output",
            str(tmp_path / "out.json"),
        ]
    )
    assert status == 1
    assert "file not found" in capsys.readouterr().err


def test_cli_handles_an_empty_prompt_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No prompts still writes a valid, empty result file."""
    files = _write_inputs(tmp_path)
    files["prompts"].write_text("[]", encoding="utf-8")
    output = tmp_path / "results.json"
    status = main(
        [
            "--functions_definition",
            str(files["functions"]),
            "--input",
            str(files["prompts"]),
            "--output",
            str(output),
        ]
    )
    assert status == 0
    assert json.loads(output.read_text(encoding="utf-8")) == []


def test_overflowing_number_stays_finite(vocab_path: Path) -> None:
    """A huge exponent is clamped, never written as ``Infinity``.

    JSON has no way to spell infinity, so a number the model pushes
    past the float range has to be brought back to a finite value.
    """
    decoder = _decoder(vocab_path, "1e400}")
    decoder.start([])
    value, _follow = decoder.read_number(False, ["}"])
    assert math.isfinite(value)
    json.dumps(value, allow_nan=False)

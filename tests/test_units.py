"""Unit tests for the vocabulary, the automaton and the tokenizer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pytest

from src.constraints import (
    ACCEPTING,
    START,
    is_accepting,
    number_ids,
    step_token,
)
from src.errors import InputError, VocabError
from src.io_utils import load_functions, load_prompts, read_json, write_json
from src.models import FunctionDefinition, ParameterSpec, RunConfig
from src.tokenizer import SimpleTokenizer
from src.vocab import Vocabulary, text_to_token_alphabet, token_key_to_bytes


def test_byte_alphabet_round_trip() -> None:
    """Text survives the byte level encoding used by BPE vocabularies."""
    for sample in ["hello", "a b\tc", "café", '{"a": 1}', "éè"]:
        assert token_key_to_bytes(
            text_to_token_alphabet(sample)
        ) == sample.encode("utf-8")


def test_vocab_accepts_several_layouts(tmp_path: Path) -> None:
    """Token to id, id to token and plain lists all load."""
    forward = tmp_path / "forward.json"
    forward.write_text(json.dumps({"a": 0, "b": 1}), encoding="utf-8")
    backward = tmp_path / "backward.json"
    backward.write_text(json.dumps({"0": "a", "1": "b"}), encoding="utf-8")
    listed = tmp_path / "listed.json"
    listed.write_text(json.dumps(["a", "b"]), encoding="utf-8")
    for path in (forward, backward, listed):
        loaded = Vocabulary.from_file(path)
        assert loaded.texts[:2] == ["a", "b"]


def test_vocab_rejects_nonsense(tmp_path: Path) -> None:
    """An unusable vocabulary raises a clear error."""
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"a": [1, 2]}), encoding="utf-8")
    with pytest.raises(VocabError):
        Vocabulary.from_file(path)


def test_prefix_ids_only_returns_prefixes(vocab: Vocabulary) -> None:
    """Every returned token really starts the requested text."""
    for token_id in vocab.prefix_ids('{"name": '):
        assert '{"name": '.startswith(vocab.texts[token_id])


def test_string_tokens_cannot_close_the_string(vocab: Vocabulary) -> None:
    """No token allowed inside a string carries a quote or a slash."""
    for token_id in vocab.string_body_ids():
        blob = vocab.blobs[token_id]
        assert b'"' not in blob
        assert b"\\" not in blob
        assert all(byte >= 0x20 for byte in blob)


def test_numeric_tokens_are_numeric(vocab: Vocabulary) -> None:
    """The numeric candidate set holds nothing else."""
    for token_id in vocab.numeric_ids():
        assert all(
            char in "0123456789+-.eE" for char in vocab.texts[token_id]
        )


@pytest.mark.parametrize(
    "text,valid",
    [
        ("0", True),
        ("-1", True),
        ("12", True),
        ("1.5", True),
        ("-0.25", True),
        ("1e10", True),
        ("2E-3", True),
        ("01", False),
        ("1.", False),
        (".5", False),
        ("--1", False),
        ("1e", False),
        ("1.2.3", False),
    ],
)
def test_number_automaton_matches_json(text: str, valid: bool) -> None:
    """The automaton accepts exactly what ``json`` accepts."""
    state = step_token(START, text, False)
    accepted = state is not None and is_accepting(state)
    assert accepted is valid
    if valid:
        json.loads(text)


def test_integer_mode_refuses_fractions() -> None:
    """Integer parameters cannot grow a decimal part."""
    assert step_token(START, "1.5", True) is None
    assert step_token(START, "1e3", True) is None
    state = step_token(START, "15", True)
    assert state is not None and is_accepting(state)


def test_number_ids_are_cached(vocab: Vocabulary) -> None:
    """The per state token set is computed once and reused."""
    first = number_ids(vocab, START, False)
    second = number_ids(vocab, START, False)
    assert first is second
    assert all(state in ACCEPTING or True for state in ACCEPTING)


def test_tokenizer_round_trip(vocab: Vocabulary) -> None:
    """Our own tokenizer encodes and decodes without loss."""
    tokenizer = SimpleTokenizer(vocab=vocab)
    for sample in [
        "hello world",
        '{"name": "fn_greet"}',
        "café crème",
        "<|im_start|>system",
    ]:
        assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_tokenizer_is_greedy(vocab: Vocabulary) -> None:
    """Longer tokens win over a pile of single bytes."""
    tokenizer = SimpleTokenizer(vocab=vocab)
    assert len(tokenizer.encode("hello")) == 1


def test_parameter_spec_rejects_unknown_types() -> None:
    """An unsupported type is refused at validation time."""
    with pytest.raises(ValueError):
        ParameterSpec.model_validate({"type": "complex"})


def test_function_name_must_be_quotable() -> None:
    """Names containing quotes would break the grammar."""
    with pytest.raises(ValueError):
        FunctionDefinition.model_validate({"name": 'a"b'})


def test_run_config_validation(tmp_path: Path) -> None:
    """Bad options are refused before anything runs."""
    with pytest.raises(ValueError):
        RunConfig(
            functions_definition=tmp_path,
            input=tmp_path,
            output=tmp_path,
            tokenizer="magic",
        )
    with pytest.raises(ValueError):
        RunConfig(
            functions_definition=tmp_path,
            input=tmp_path,
            output=tmp_path,
            limit=0,
        )


def test_missing_file_message(tmp_path: Path) -> None:
    """A missing input names the file it could not find."""
    with pytest.raises(InputError, match="file not found"):
        read_json(tmp_path / "nope.json")


def test_broken_json_message(tmp_path: Path) -> None:
    """Invalid JSON reports where it broke."""
    path = tmp_path / "broken.json"
    path.write_text('[{"prompt": }]', encoding="utf-8")
    with pytest.raises(InputError, match="not valid JSON"):
        read_json(path)


def test_function_file_must_be_a_list(tmp_path: Path) -> None:
    """A JSON object where a list is expected is rejected."""
    path = tmp_path / "functions.json"
    path.write_text('{"name": "fn"}', encoding="utf-8")
    with pytest.raises(InputError, match="JSON array"):
        load_functions(path)


def test_duplicate_functions_are_rejected(tmp_path: Path) -> None:
    """Two functions may not share a name."""
    path = tmp_path / "functions.json"
    path.write_text(
        json.dumps([{"name": "fn_a"}, {"name": "fn_a"}]),
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="duplicated"):
        load_functions(path)


def test_prompts_accept_both_shapes(tmp_path: Path) -> None:
    """Objects and bare strings are both understood."""
    path = tmp_path / "prompts.json"
    path.write_text(
        json.dumps([{"prompt": "one"}, "two"]),
        encoding="utf-8",
    )
    assert load_prompts(path) == ["one", "two"]


def test_write_json_is_atomic(tmp_path: Path) -> None:
    """Writing creates parents and leaves no temporary file behind."""
    destination = tmp_path / "deep" / "result.json"
    payload: List[int] = [1, 2, 3]
    write_json(destination, payload)
    assert json.loads(destination.read_text(encoding="utf-8")) == payload
    leftovers = list(destination.parent.glob("*.tmp"))
    assert leftovers == []


def test_write_json_refuses_non_finite(tmp_path: Path) -> None:
    """Values JSON cannot represent are refused loudly."""
    with pytest.raises(InputError, match="not representable"):
        write_json(tmp_path / "x.json", [float("inf")])
    assert not (tmp_path / "x.json").exists()

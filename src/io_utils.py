"""Safe JSON reading and writing.

All file access goes through context managers and every failure is
converted into an :class:`~src.errors.InputError` carrying a message a
user can act on.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, List

from .errors import InputError
from .models import FunctionDefinition, PromptItem


def read_json(path: Path) -> Any:
    """Read and parse a JSON file.

    Args:
        path: File to read.

    Returns:
        The decoded JSON document.

    Raises:
        InputError: The file is missing, unreadable or invalid JSON.
    """
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise InputError(f"file not found: {path}") from exc
    except IsADirectoryError as exc:
        raise InputError(f"expected a file but got a folder: {path}") from exc
    except PermissionError as exc:
        raise InputError(f"permission denied: {path}") from exc
    except UnicodeDecodeError as exc:
        raise InputError(f"{path} is not valid UTF-8 text") from exc
    except json.JSONDecodeError as exc:
        raise InputError(
            f"{path} is not valid JSON (line {exc.lineno}, "
            f"column {exc.colno}): {exc.msg}"
        ) from exc


def write_json(path: Path, payload: Any) -> None:
    """Write ``payload`` as pretty printed JSON, atomically.

    The document is written to a temporary file in the destination
    folder and then moved into place, so an interrupted run can never
    leave a half written result file behind.

    Args:
        path: Destination file.
        payload: Any JSON serialisable object.

    Raises:
        InputError: The destination cannot be created or written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            dir=str(path.parent),
            delete=False,
        )
        with handle:
            json.dump(
                payload,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
        os.replace(handle.name, path)
    except OSError as exc:
        raise InputError(f"cannot write {path}: {exc}") from exc
    except ValueError as exc:
        raise InputError(
            f"cannot write {path}: "
            f"the payload is not representable in JSON: {exc}"
        ) from exc


def load_functions(path: Path) -> List[FunctionDefinition]:
    """Load and validate the function catalogue.

    Args:
        path: Path to ``functions_definition.json``.

    Returns:
        The declared functions, in file order.

    Raises:
        InputError: The document is not a non empty list of valid
            function definitions, or two functions share a name.
    """
    raw = read_json(path)
    if not isinstance(raw, list):
        raise InputError(
            f"{path} must contain a JSON array of function definitions"
        )
    if not raw:
        raise InputError(f"{path} declares no function to call")
    functions: List[FunctionDefinition] = []
    for index, entry in enumerate(raw):
        try:
            functions.append(FunctionDefinition.model_validate(entry))
        except ValueError as exc:
            raise InputError(
                f"{path}: function #{index + 1} is invalid: {exc}"
            ) from exc
    names = [function.name for function in functions]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        raise InputError(
            f"{path}: duplicated function names: {sorted(duplicates)}"
        )
    return functions


def load_prompts(path: Path) -> List[str]:
    """Load the natural language prompts to process.

    Accepts either a list of objects carrying a ``prompt`` key or a
    plain list of strings, since both shapes appear in the wild.

    Args:
        path: Path to ``function_calling_tests.json``.

    Returns:
        The prompts, in file order.

    Raises:
        InputError: The document is not a list of usable prompts.
    """
    raw = read_json(path)
    if not isinstance(raw, list):
        raise InputError(f"{path} must contain a JSON array of prompts")
    prompts: List[str] = []
    for index, entry in enumerate(raw):
        if isinstance(entry, str):
            prompts.append(entry)
            continue
        try:
            prompts.append(PromptItem.model_validate(entry).prompt)
        except ValueError as exc:
            raise InputError(
                f"{path}: prompt #{index + 1} is invalid: {exc}"
            ) from exc
    return prompts

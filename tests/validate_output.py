"""Independent checker for a produced result file.

This is deliberately written against the subject's validation rules
rather than against the implementation, so it can catch a mistake the
decoder and its unit tests would agree on.

Usage::

    uv run python -m tests.validate_output \
        data/input/functions_definition.json \
        data/output/function_calling_results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

EXPECTED_KEYS = {"prompt", "name", "parameters"}


def _reject(constant: str) -> Any:
    """Refuse the Python only constants JSON does not define."""
    raise ValueError(f"{constant} is not valid JSON")


def _strict_load(path: Path) -> Any:
    """Parse JSON, rejecting Infinity, -Infinity and NaN."""
    return json.loads(path.read_text("utf-8"), parse_constant=_reject)


def _type_ok(value: Any, spec: Dict[str, Any]) -> bool:
    """Whether ``value`` matches one declared parameter type."""
    kind = spec.get("type")
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(
            value, bool
        )
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "array":
        if not isinstance(value, list):
            return False
        items = spec.get("items", {"type": "string"})
        return all(_type_ok(item, items) for item in value)
    if kind == "object":
        if not isinstance(value, dict):
            return False
        properties = spec.get("properties", {})
        if set(value) != set(properties):
            return False
        return all(
            _type_ok(value[key], sub) for key, sub in properties.items()
        )
    return False


def check(functions_path: Path, results_path: Path) -> List[str]:
    """Return every rule violation found in ``results_path``."""
    problems: List[str] = []
    functions = {
        entry["name"]: entry
        for entry in _strict_load(functions_path)
    }
    results = _strict_load(results_path)
    if not isinstance(results, list):
        return ["the result file is not a JSON array"]
    for index, entry in enumerate(results, start=1):
        label = f"entry {index}"
        if not isinstance(entry, dict):
            problems.append(f"{label}: not an object")
            continue
        if set(entry) != EXPECTED_KEYS:
            problems.append(
                f"{label}: keys are {sorted(entry)}, expected "
                f"{sorted(EXPECTED_KEYS)}"
            )
            continue
        declared = functions.get(entry["name"])
        if declared is None:
            problems.append(
                f"{label}: unknown function {entry['name']!r}"
            )
            continue
        expected = declared.get("parameters", {})
        got = entry["parameters"]
        if not isinstance(got, dict):
            problems.append(f"{label}: parameters is not an object")
            continue
        if set(got) != set(expected):
            problems.append(
                f"{label}: arguments are {sorted(got)}, expected "
                f"{sorted(expected)}"
            )
            continue
        for key, spec in expected.items():
            if not _type_ok(got[key], spec):
                problems.append(
                    f"{label}: argument {key!r} is {got[key]!r}, "
                    f"which is not a {spec.get('type')}"
                )
    return problems


def main() -> int:
    """Run the checker from the command line."""
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    try:
        problems = check(Path(sys.argv[1]), Path(sys.argv[2]))
    except ValueError as exc:
        print(f"FAIL the result file is not valid JSON: {exc}")
        return 1
    results = _strict_load(Path(sys.argv[2]))
    for problem in problems:
        print(f"FAIL {problem}")
    if problems:
        print(f"{len(problems)} problem(s) in {len(results)} entries")
        return 1
    print(f"OK  {len(results)} entries, every rule satisfied")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Command line entry point.

Reads the two input files, runs every prompt through the constrained
decoder and writes the result file. Any expected failure is reported
as a single readable line rather than a traceback.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from .engine import Engine, PromptOutcome, summarise
from .errors import CallMeMaybeError
from .io_utils import load_functions, load_prompts, write_json
from .models import RunConfig
from .sdk import load_model
from .vocab import Vocabulary

DEFAULT_FUNCTIONS = Path("data/input/functions_definition.json")
DEFAULT_INPUT = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT = Path("data/output/function_calling_results.json")


def build_parser() -> argparse.ArgumentParser:
    """Describe every accepted command line option."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description=(
            "Translate natural language prompts into function calls "
            "using constrained decoding."
        ),
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=DEFAULT_FUNCTIONS,
        help="function catalogue (default: %(default)s)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="prompts to process (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="result file to write (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        dest="model_name",
        default="Qwen/Qwen3-0.6B",
        help="model to load (default: %(default)s)",
    )
    parser.add_argument(
        "--tokenizer",
        choices=("sdk", "own"),
        default="sdk",
        help="prompt tokenizer backend (default: %(default)s)",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="print the token by token generation of every prompt",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only process the first N prompts",
    )
    return parser


def _report(outcomes: Sequence[PromptOutcome], destination: Path) -> None:
    """Print a short summary of the run."""
    stats = summarise(outcomes)
    valid = sum(
        1
        for outcome in outcomes
        if _is_valid_json(outcome.call.model_dump())
    )
    print(f"prompts processed : {stats.prompts}")
    print(f"valid JSON        : {valid}/{stats.prompts}")
    print(f"recovered         : {stats.recovered}")
    print(
        f"tokens            : {stats.tokens} "
        f"({stats.forward_passes} forward passes, "
        f"{stats.fast_forwarded} fast forwarded)"
    )
    print(f"time              : {stats.seconds:.1f}s")
    print(f"written to        : {destination}")
    for outcome in outcomes:
        if outcome.recovered:
            print(
                f"  recovered: {outcome.call.prompt!r} -> "
                f"{outcome.reason}",
                file=sys.stderr,
            )


def _is_valid_json(payload: object) -> bool:
    """Whether ``payload`` survives a JSON round trip."""
    try:
        json.loads(json.dumps(payload))
    except (TypeError, ValueError):
        return False
    return True


def run(config: RunConfig) -> int:
    """Execute a full run.

    Args:
        config: The validated command line configuration.

    Returns:
        The process exit status.
    """
    functions = load_functions(config.functions_definition)
    prompts = load_prompts(config.input)
    if config.limit is not None:
        prompts = prompts[: config.limit]
    if not prompts:
        print("no prompt to process", file=sys.stderr)
        write_json(config.output, [])
        return 0
    model = load_model(config.model_name)
    vocab = Vocabulary.from_file(Path(model.get_path_to_vocab_file()))
    engine = Engine(
        llm=model,
        vocab=vocab,
        functions=functions,
        use_own_tokenizer=config.tokenizer == "own",
    )
    outcomes = engine.run_all(prompts)
    payload: List[object] = [
        outcome.call.model_dump() for outcome in outcomes
    ]
    write_json(config.output, payload)
    if config.trace:
        for outcome in outcomes:
            if outcome.trace is not None:
                print(outcome.trace.render())
                print()
    _report(outcomes, config.output)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse arguments and run, converting errors into messages.

    Args:
        argv: Argument list, defaulting to ``sys.argv``.

    Returns:
        The process exit status.
    """
    arguments = build_parser().parse_args(argv)
    try:
        config = RunConfig(
            functions_definition=arguments.functions_definition,
            input=arguments.input,
            output=arguments.output,
            model_name=arguments.model_name,
            tokenizer=arguments.tokenizer,
            trace=arguments.trace,
            limit=arguments.limit,
        )
        return run(config)
    except CallMeMaybeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: invalid option: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130

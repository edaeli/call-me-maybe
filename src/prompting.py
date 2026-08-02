"""Prompt construction.

Constrained decoding guarantees the *shape* of the answer, never its
*content*: the model still has to pick the right function and copy the
right values. That is entirely the prompt's job, which is why the
function catalogue is rendered in full, with types, right before the
request.
"""

from __future__ import annotations

from typing import List

from .models import FunctionDefinition, ParameterSpec

CHAT_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{user}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)

PLAIN_TEMPLATE = "{system}\n\n{user}\n\nAnswer:\n"

INSTRUCTIONS = (
    "You are a function calling engine. You never answer a request "
    "yourself: you choose the one function that answers it and you "
    "fill in its arguments.\n\n"
    "Reply with a single JSON object shaped exactly like\n"
    '{"name": "<function>", "parameters": {"<argument>": <value>}}\n\n'
    "Take argument values straight from the request, keep the type "
    "each argument declares, and never invent an argument that is not "
    "listed."
)


def _describe(spec: ParameterSpec) -> str:
    """Render one parameter type, including nested containers."""
    if spec.type == "array" and spec.items is not None:
        return f"array of {_describe(spec.items)}"
    if spec.type == "object" and spec.properties:
        inner = ", ".join(
            f"{name}: {_describe(sub)}"
            for name, sub in spec.properties.items()
        )
        return f"object with {{{inner}}}"
    return spec.type


def render_catalogue(functions: List[FunctionDefinition]) -> str:
    """Render the available functions as a readable list.

    Args:
        functions: The declared function catalogue.

    Returns:
        One line per function, with typed arguments.
    """
    lines: List[str] = []
    for function in functions:
        arguments = ", ".join(
            f"{name}: {_describe(spec)}"
            for name, spec in function.parameters.items()
        )
        head = f"- {function.name}({arguments})"
        if function.description:
            lines.append(f"{head}: {function.description}")
        else:
            lines.append(head)
    return "\n".join(lines)


def build_prompt(
    functions: List[FunctionDefinition],
    request: str,
    chat: bool,
) -> str:
    """Assemble the full prompt handed to the model.

    Args:
        functions: The declared function catalogue.
        request: The natural language request to translate.
        chat: Use the chat template when the vocabulary has the
            matching control tokens.

    Returns:
        The prompt text, ready to be tokenised.
    """
    system = f"{INSTRUCTIONS}\n\nAvailable functions:\n" + render_catalogue(
        functions
    )
    user = f"Request: {request}"
    template = CHAT_TEMPLATE if chat else PLAIN_TEMPLATE
    return template.format(system=system, user=user)

"""Pydantic models for inputs, outputs and run configuration.

Every structure that crosses a file boundary is validated here, so the
rest of the code can assume well formed data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCALAR_TYPES = frozenset({"string", "number", "integer", "boolean"})
CONTAINER_TYPES = frozenset({"array", "object"})
KNOWN_TYPES = SCALAR_TYPES | CONTAINER_TYPES


class ParameterSpec(BaseModel):
    """JSON-schema-like description of a single parameter.

    Attributes:
        type: One of ``KNOWN_TYPES``.
        description: Optional free text shown to the model.
        enum: Optional closed set of allowed string values.
        items: Element specification, for ``array`` parameters.
        properties: Field specifications, for ``object`` parameters.
    """

    model_config = ConfigDict(extra="ignore")

    type: str
    description: Optional[str] = None
    enum: Optional[List[Any]] = None
    items: Optional["ParameterSpec"] = None
    properties: Dict[str, "ParameterSpec"] = Field(default_factory=dict)

    @field_validator("type")
    @classmethod
    def _known_type(cls, value: str) -> str:
        """Reject any type the constrained decoder cannot enforce."""
        if value not in KNOWN_TYPES:
            raise ValueError(
                f"unsupported parameter type {value!r}, expected one "
                f"of {sorted(KNOWN_TYPES)}"
            )
        return value


class FunctionDefinition(BaseModel):
    """One callable function offered to the model."""

    model_config = ConfigDict(extra="ignore")

    name: str
    description: str = ""
    parameters: Dict[str, ParameterSpec] = Field(default_factory=dict)
    returns: Optional[ParameterSpec] = None

    @field_validator("name")
    @classmethod
    def _usable_name(cls, value: str) -> str:
        """Ensure the name can be embedded in a JSON string."""
        if not value.strip():
            raise ValueError("function name must not be empty")
        if '"' in value or "\\" in value:
            raise ValueError(
                f"function name {value!r} may not contain quotes or "
                "backslashes"
            )
        return value


class PromptItem(BaseModel):
    """One natural language request read from the test file."""

    model_config = ConfigDict(extra="ignore")

    prompt: str


class FunctionCall(BaseModel):
    """One entry of the result file.

    The key set is exactly ``prompt``, ``name`` and ``parameters`` as
    required by the subject.
    """

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: Dict[str, Any] = Field(default_factory=dict)


class RunConfig(BaseModel):
    """Validated command line configuration."""

    model_config = ConfigDict(extra="forbid")

    functions_definition: Path
    input: Path
    output: Path
    model_name: str = "Qwen/Qwen3-0.6B"
    tokenizer: str = "sdk"
    trace: bool = False
    limit: Optional[int] = None

    @field_validator("tokenizer")
    @classmethod
    def _known_tokenizer(cls, value: str) -> str:
        """Only the two implemented tokenizer backends are allowed."""
        if value not in {"sdk", "own"}:
            raise ValueError("tokenizer must be 'sdk' or 'own'")
        return value

    @field_validator("limit")
    @classmethod
    def _positive_limit(cls, value: Optional[int]) -> Optional[int]:
        """A limit of zero or less would make the run pointless."""
        if value is not None and value <= 0:
            raise ValueError("limit must be a positive integer")
        return value


ParameterSpec.model_rebuild()

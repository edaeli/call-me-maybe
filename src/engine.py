"""Turning natural language prompts into validated function calls.

This module walks the schema and drives the decoder. The walk is what
makes the output correct by construction: at every point either the
schema fixes the next characters, in which case they are emitted
without asking the model, or a value is expected, in which case the
model chooses but only among tokens the declared type allows.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, PrivateAttr

from .decoder import ConstrainedDecoder
from .errors import CallMeMaybeError, DecodeError
from .models import FunctionCall, FunctionDefinition, ParameterSpec
from .prompting import build_prompt
from .tokenizer import SimpleTokenizer
from .trace import GenerationTrace
from .vocab import Vocabulary

#: Upper bound on generated array length, to keep runs finite.
MAX_ARRAY_ITEMS = 16


def default_value(spec: ParameterSpec) -> Any:
    """Return a schema valid placeholder for ``spec``.

    Used by the recovery path so a failed prompt still produces an
    entry with the right types instead of no entry at all.
    """
    if spec.type == "string":
        return ""
    if spec.type == "integer":
        return 0
    if spec.type == "number":
        return 0.0
    if spec.type == "boolean":
        return False
    if spec.type == "array":
        return []
    return {
        name: default_value(sub) for name, sub in spec.properties.items()
    }


def _ids_from(raw: Any) -> List[int]:
    """Normalise whatever ``encode`` returned into a list of ids."""
    if isinstance(raw, dict):
        raw = raw.get("input_ids", raw)
    array = np.asarray(raw)
    return [int(value) for value in array.reshape(-1)]


class PromptOutcome(BaseModel):
    """Everything produced for a single prompt."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    call: FunctionCall
    trace: Optional[GenerationTrace] = None
    seconds: float = 0.0
    recovered: bool = False
    reason: str = ""


class Engine(BaseModel):
    """Drives the decoder over the function calling schema."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        protected_namespaces=(),
    )

    llm: Any
    vocab: Vocabulary
    functions: List[FunctionDefinition]
    use_own_tokenizer: bool = False
    max_value_tokens: int = 32

    _index: Optional[Dict[str, FunctionDefinition]] = PrivateAttr(
        default=None
    )

    @property
    def chat_ready(self) -> bool:
        """Whether the vocabulary carries the chat control tokens."""
        return "<|im_start|>" in self.vocab.by_text

    def _lookup(self, name: str) -> FunctionDefinition:
        """Find a declared function by name."""
        if self._index is None:
            self._index = {
                function.name: function for function in self.functions
            }
        found = self._index.get(name)
        if found is None:
            raise DecodeError(f"unknown function {name!r}")
        return found

    def _encode(self, text: str) -> List[int]:
        """Tokenise the prompt with the selected backend."""
        if self.use_own_tokenizer:
            return SimpleTokenizer(vocab=self.vocab).encode(text)
        try:
            return _ids_from(self.llm.encode(text))
        except Exception as exc:  # noqa: BLE001
            raise DecodeError(
                f"the prompt could not be encoded: {exc}"
            ) from exc

    @staticmethod
    def _finish(
        decoder: ConstrainedDecoder,
        follows: Sequence[str],
    ) -> str:
        """Emit whatever comes after a value.

        When only one continuation is possible it is forced, which
        costs no forward pass. When several are, the model decides.
        """
        if len(follows) == 1:
            decoder.force(follows[0])
            return follows[0]
        return decoder.choose(list(follows))

    def _value(
        self,
        decoder: ConstrainedDecoder,
        spec: ParameterSpec,
        follows: Sequence[str],
    ) -> Tuple[Any, str]:
        """Decode one value of the declared type.

        Args:
            decoder: The active decoder.
            spec: The declared parameter type.
            follows: Literals that may follow the value.

        Returns:
            The decoded value and the continuation that was emitted.
        """
        if spec.type in {"number", "integer"}:
            return decoder.read_number(spec.type == "integer", follows)
        value: Any
        if spec.type == "string":
            if spec.enum:
                options = [json.dumps(str(item)) for item in spec.enum]
                value = json.loads(decoder.choose(options))
            else:
                value = decoder.read_string()
        elif spec.type == "boolean":
            value = decoder.choose(["true", "false"]) == "true"
        elif spec.type == "array":
            value = self._array(decoder, spec)
        else:
            value = self._object(decoder, spec)
        return value, self._finish(decoder, follows)

    def _array(
        self,
        decoder: ConstrainedDecoder,
        spec: ParameterSpec,
    ) -> List[Any]:
        """Decode a JSON array of homogeneous items.

        The empty case is offered as the literal ``[]`` against ``[``
        followed by a space, so the two options stay prefix free and
        the model can express an empty list.
        """
        item = spec.items or ParameterSpec(type="string")
        if decoder.choose(["[]", "[ "]) == "[]":
            return []
        values: List[Any] = []
        for index in range(MAX_ARRAY_ITEMS):
            last = index == MAX_ARRAY_ITEMS - 1
            follows = ["]"] if last else ["]", ", "]
            value, tail = self._value(decoder, item, follows)
            values.append(value)
            if tail == "]":
                break
        return values

    def _object(
        self,
        decoder: ConstrainedDecoder,
        spec: ParameterSpec,
    ) -> Dict[str, Any]:
        """Decode a JSON object with a fixed set of keys."""
        return self._fields(decoder, spec.properties)

    def _fields(
        self,
        decoder: ConstrainedDecoder,
        fields: Dict[str, ParameterSpec],
    ) -> Dict[str, Any]:
        """Decode ``{"k": v, ...}`` for a known key set."""
        entries = list(fields.items())
        if not entries:
            decoder.force("{}")
            return {}
        decoder.force("{")
        result: Dict[str, Any] = {}
        for index, (key, sub) in enumerate(entries):
            decoder.force(f"{json.dumps(key)}: ")
            last = index == len(entries) - 1
            value, _tail = self._value(
                decoder, sub, ["}"] if last else [", "]
            )
            result[key] = value
        return result

    def _walk(
        self,
        decoder: ConstrainedDecoder,
        request: str,
    ) -> FunctionCall:
        """Generate one complete function call."""
        options = [json.dumps(f.name) for f in self.functions]
        decoder.force('{"name": ')
        name = json.loads(decoder.choose(options))
        function = self._lookup(name)
        decoder.force(', "parameters": ')
        parameters = self._fields(decoder, function.parameters)
        decoder.force("}")
        return FunctionCall(
            prompt=request, name=name, parameters=parameters
        )

    def _fallback(self, request: str) -> FunctionCall:
        """Build a schema valid answer when decoding failed."""
        function = self.functions[0]
        return FunctionCall(
            prompt=request,
            name=function.name,
            parameters={
                name: default_value(spec)
                for name, spec in function.parameters.items()
            },
        )

    def run_one(self, request: str) -> PromptOutcome:
        """Translate a single request into a function call.

        Any failure is caught and turned into a schema valid fallback,
        so one bad prompt can never take the whole run down.

        Args:
            request: The natural language request.

        Returns:
            The decoded call plus timing and recovery information.
        """
        started = time.perf_counter()
        trace = GenerationTrace(prompt=request)
        decoder = ConstrainedDecoder(
            llm=self.llm,
            vocab=self.vocab,
            trace=trace,
            max_value_tokens=self.max_value_tokens,
        )
        recovered = False
        reason = ""
        try:
            prompt = build_prompt(self.functions, request, self.chat_ready)
            decoder.start(self._encode(prompt))
            call = self._walk(decoder, request)
            json.loads(decoder.text)
        except (CallMeMaybeError, ValueError) as exc:
            call = self._fallback(request)
            recovered = True
            reason = str(exc)
        return PromptOutcome(
            call=call,
            trace=trace,
            seconds=time.perf_counter() - started,
            recovered=recovered,
            reason=reason,
        )

    def run_all(self, requests: Sequence[str]) -> List[PromptOutcome]:
        """Translate every request in order.

        Args:
            requests: The natural language requests.

        Returns:
            One outcome per request, in the same order.
        """
        return [self.run_one(request) for request in requests]


class RunSummary(BaseModel):
    """Aggregate numbers describing a finished run."""

    model_config = ConfigDict(extra="forbid")

    prompts: int = 0
    recovered: int = 0
    seconds: float = 0.0
    tokens: int = 0
    forward_passes: int = 0

    @property
    def fast_forwarded(self) -> int:
        """Tokens emitted without a forward pass."""
        return self.tokens - self.forward_passes


def summarise(outcomes: Sequence[PromptOutcome]) -> RunSummary:
    """Aggregate the outcomes of a run.

    Args:
        outcomes: Everything :meth:`Engine.run_all` produced.

    Returns:
        The aggregate numbers reported on the command line.
    """
    traces = [out.trace for out in outcomes if out.trace is not None]
    return RunSummary(
        prompts=len(outcomes),
        recovered=sum(1 for out in outcomes if out.recovered),
        seconds=sum(out.seconds for out in outcomes),
        tokens=sum(len(trace.steps) for trace in traces),
        forward_passes=sum(trace.model_calls for trace in traces),
    )

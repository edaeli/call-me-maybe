"""Recording and rendering of the generation process.

Every token the decoder commits to is recorded together with the size
of the legal set it was chosen from. That number is the interesting
one: it shows how much freedom the model actually had at each step,
and therefore how much work the constraint did.
"""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, ConfigDict, Field


class TraceStep(BaseModel):
    """One committed token."""

    model_config = ConfigDict(extra="forbid")

    token_id: int
    text: str
    kind: str
    allowed: int
    forced: bool


class GenerationTrace(BaseModel):
    """The ordered list of steps taken for one prompt."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = ""
    steps: List[TraceStep] = Field(default_factory=list)

    def add(
        self,
        token_id: int,
        text: str,
        kind: str,
        allowed: int,
        forced: bool,
    ) -> None:
        """Append one step to the trace."""
        self.steps.append(
            TraceStep(
                token_id=token_id,
                text=text,
                kind=kind,
                allowed=allowed,
                forced=forced,
            )
        )

    @property
    def model_calls(self) -> int:
        """How many steps really needed a forward pass."""
        return sum(1 for step in self.steps if not step.forced)

    def render(self) -> str:
        """Draw the trace as a readable table.

        Returns:
            A multi line string ready to be printed.
        """
        header = f"  prompt: {self.prompt}"
        rule = "  " + "-" * 68
        lines = [header, rule, f"  {'step':>4} {'source':<8} "
                 f"{'legal':>7}  {'token':<18} output"]
        lines.append(rule)
        produced = ""
        for index, step in enumerate(self.steps, start=1):
            produced += step.text
            source = "forced" if step.forced else step.kind
            legal = "-" if step.forced else str(step.allowed)
            shown = step.text.replace("\n", "\\n")
            lines.append(
                f"  {index:>4} {source:<8} {legal:>7}  "
                f"{shown!r:<18} {produced}"
            )
        lines.append(rule)
        lines.append(
            f"  {len(self.steps)} tokens, {self.model_calls} forward "
            f"passes, {len(self.steps) - self.model_calls} fast forwarded"
        )
        return "\n".join(lines)

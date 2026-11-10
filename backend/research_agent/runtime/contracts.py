from __future__ import annotations

import asyncio
from abc import ABC
from dataclasses import dataclass, field
from typing import ClassVar, Generic, TypeVar

from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.models import (
    EvidenceItem,
    TurnScopedRequest,
)


class ToolInput(BaseModel):
    """Base class for all tool input models."""

    model_config = ConfigDict(extra="forbid")


@dataclass
class ToolContext:
    """Per-call runtime dependencies that are not tool arguments."""

    db: AsyncSession
    request: TurnScopedRequest


@dataclass
class ToolResult:
    """Result returned by a tool execution."""

    tool_name: str
    summary: str
    content: str
    evidence_items: list[EvidenceItem] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


InputT = TypeVar("InputT", bound=ToolInput)


class Tool(ABC, Generic[InputT]):
    """A stateless, typed tool definition.

    Concrete tools declare metadata as class attributes and implement execute().

    Instances are shared across calls.
    Per-request runtime state belongs in ToolContext.
    """

    name: ClassVar[str]
    description: ClassVar[str]

    input_model: ClassVar[type[InputT] | None] = None

    read_only: ClassVar[bool] = True
    risk_level: ClassVar[str] = "low"
    tags: ClassVar[tuple[str, ...]] = ()
    intent: ClassVar[str] = ""

    def input_schema(self) -> dict[str, object]:
        """Return the JSON Schema for this tool's arguments."""

        if self.input_model is None:
            raise NotImplementedError(
                f"{type(self).__name__} must set input_model "
                "or override input_schema()"
            )

        return self.input_model.model_json_schema()

    def validate(
        self,
        raw_arguments: dict[str, object],
    ) -> InputT:
        """Validate raw LLM arguments into a typed input model."""

        if self.input_model is None:
            raise NotImplementedError(
                f"{type(self).__name__} must set input_model "
                "or override validate()"
            )

        return self.input_model.model_validate(raw_arguments)

    def execute(
        self,
        ctx: ToolContext,
        args: InputT,
    ) -> ToolResult:
        """Synchronous execution path."""

        raise NotImplementedError(
            f"{type(self).__name__} must implement "
            "execute() or execute_async()"
        )

    async def execute_async(
        self,
        ctx: ToolContext,
        args: InputT,
    ) -> ToolResult:
        """Async execution path used by ToolRegistry."""

        return await asyncio.to_thread(
            self.execute,
            ctx,
            args,
        )
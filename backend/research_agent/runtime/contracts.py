from __future__ import annotations

import asyncio
from abc import ABC
from dataclasses import dataclass, field
from typing import ClassVar, Generic, TypeVar

from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from backend.research_agent.context.models import BuildContextResponse, EvidenceItem, TurnScopedRequest


class ToolInput(BaseModel):
    """Base class for all tool input models."""

    model_config = ConfigDict(extra="forbid")


@dataclass
class ToolContext:
    """Per-call runtime dependencies that are not tool arguments."""

    db: Session
    request: TurnScopedRequest
    build_context: BuildContextResponse


@dataclass
class ToolResult:
    """Result returned by a tool execution.

    This intentionally mirrors AgentToolObservation so the runtime can be wired
    into the existing agent loop without changing the observation contract yet.
    """

    tool_name: str
    summary: str
    content: str
    evidence_items: list[EvidenceItem] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


InputT = TypeVar("InputT", bound=ToolInput)


class Tool(ABC, Generic[InputT]):
    """A stateless, typed tool definition.

    Concrete tools declare metadata as class attributes and implement execute().
    Instances are shared across calls; per-request state belongs in ToolContext.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    # Local tools set this; MCPToolAdapter has no Pydantic model and
    # overrides input_schema()/validate() instead.
    input_model: ClassVar[type[InputT] | None] = None
    read_only: ClassVar[bool] = True
    risk_level: ClassVar[str] = "low"
    tags: ClassVar[tuple[str, ...]] = ()
    intent: ClassVar[str] = ""

    def input_schema(self) -> dict[str, object]:
        """JSON Schema for this tool's arguments.

        Local tools get this for free from input_model. MCPToolAdapter
        overrides it with the schema the remote server sent.
        """
        if self.input_model is None:
            raise NotImplementedError(f"{type(self).__name__} must set input_model or override input_schema()")
        return self.input_model.model_json_schema()

    def validate(self, raw_arguments: dict[str, object]) -> InputT:
        """Validate raw LLM arguments into a typed input model."""
        if self.input_model is None:
            raise NotImplementedError(f"{type(self).__name__} must set input_model or override validate()")
        return self.input_model.model_validate(raw_arguments)

    def execute(self, ctx: ToolContext, args: InputT) -> ToolResult:
        """Synchronous execution path. Most local tools only implement this."""
        raise NotImplementedError(f"{type(self).__name__} must implement execute() or execute_async()")

    async def execute_async(self, ctx: ToolContext, args: InputT) -> ToolResult:
        """Async execution path used by ToolRegistry.

        Tools whose work is genuinely async (MCPToolAdapter) override this
        directly. Sync tools get this default: it runs execute() in a worker
        thread so the event loop never blocks on it.
        """
        return await asyncio.to_thread(self.execute, ctx, args)


from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from backend.research_agent.runtime.contracts import Tool, ToolContext, ToolInput, ToolResult
from backend.research_agent.runtime.errors import (
    ToolError,
    ToolExecutionError,
    ToolInputError,
    UnknownToolError,
)


def _format_validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    return [
        {
            "loc": list(error.get("loc", ())),
            "msg": str(error.get("msg", "")),
            "type": str(error.get("type", "")),
        }
        for error in exc.errors()
    ]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any]] = {}

    def register(self, tool: Tool[Any]) -> None:
        name = str(getattr(tool, "name", "") or "").strip()
        description = str(getattr(tool, "description", "") or "").strip()

        if not name:
            raise ValueError("Tool name must not be empty")
        if not description:
            raise ValueError(f"Tool {name} must have a description")
        try:
            tool.input_schema()
        except NotImplementedError as exc:
            raise ValueError(f"Tool {name} must declare input_model or override input_schema()") from exc
        if name in self._tools:
            raise ValueError(f"Duplicate tool: {name}")
        #把工具注册到列表中
        self._tools[name] = tool

    def get(self, name: str) -> Tool[Any]:
        tool = self._tools.get(name)
        if tool is None:
            raise UnknownToolError(name)
        return tool

    def list_tools(self) -> list[Tool[Any]]:
        return [self._tools[name] for name in sorted(self._tools)]

    def validate(self, name: str, raw_arguments: dict[str, object]) -> ToolInput:
        tool = self.get(name)
        try:
            return tool.validate(raw_arguments)
        except ValidationError as exc:
            raise ToolInputError(
                name,
                _format_validation_errors(exc),
                raw_arguments,
            ) from exc

    async def execute(
        self,
        name: str,
        ctx: ToolContext,
        raw_arguments: dict[str, object],
    ) -> ToolResult:
        tool = self.get(name)
        args = self.validate(name, raw_arguments)

        try:
            result = await tool.execute_async(ctx, args)
        except ToolError:
            raise
        except Exception as exc:
            raise ToolExecutionError(name, exc) from exc

        if not isinstance(result, ToolResult):
            raise ToolExecutionError(
                name,
                TypeError("tool returned a non-ToolResult value"),
            )
        return result
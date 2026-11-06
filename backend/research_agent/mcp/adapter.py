
from __future__ import annotations

import json
import re
from typing import Any

import jsonschema
from mcp.types import Tool as MCPTool

from backend.research_agent.runtime.contracts import (
    Tool,
    ToolContext,
    ToolResult,
)
from backend.research_agent.runtime.errors import (
    ToolExecutionError,
    ToolInputError,
)

_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class MCPToolAdapter(Tool[Any]):
    """Adapt a remote MCP tool to the project's Tool interface."""

    def __init__(
        self,
        manager: Any,
        server_name: str,
        tool_info: MCPTool,
    ) -> None:
        self._manager = manager
        self._server_name = server_name
        self._remote_name = tool_info.name
        self._schema = dict(tool_info.input_schema or {})

        self.name = f"{server_name}__{tool_info.name}"
        self.description = tool_info.description or ""

        annotations = tool_info.annotations
        self.read_only = (
            annotations is not None
            and annotations.read_only_hint is True
        )

        self.risk_level = (
            "low" if self.read_only else "medium"
        )
        self.tags = ("mcp", server_name)

        if not _NAME_PATTERN.fullmatch(self.name):
            raise ValueError(
                f"Invalid MCP tool name: {self.name}"
            )

    def input_schema(self) -> dict[str, object]:
        return self._schema

    def validate(
        self,
        raw_arguments: dict[str, object],
    ) -> dict[str, object]:

        try:
            jsonschema.validate(
                raw_arguments,
                self._schema,
            )
        except jsonschema.ValidationError as exc:
            raise ToolInputError(
                self.name,
                [{
                    "loc": list(exc.path),
                    "msg": exc.message,
                    "type": "mcp_schema",
                }],
                raw_arguments,
            ) from exc

        return dict(raw_arguments)

    async def execute_async(
        self,
        ctx: ToolContext,
        args: dict[str, object],
    ) -> ToolResult:

        # Defense in depth, even if Registry already validates.
        validated_args = self.validate(args)

        try:
            result = await self._manager.call_tool(
                self._server_name,
                self._remote_name,
                validated_args,
            )
        except Exception as exc:
            raise ToolExecutionError(
                self.name,
                exc,
            ) from exc

        if result.is_error:
            error_text = "\n".join(
                block.text
                for block in result.content
                if getattr(block, "type", None) == "text"
            )

            raise ToolExecutionError(
                self.name,
                RuntimeError(
                    error_text or "MCP tool returned an error"
                ),
            )

        text = "\n".join(
            block.text
            for block in result.content
            if getattr(block, "type", None) == "text"
        )

        structured = result.structured_content

        if not text and structured is not None:
            text = json.dumps(
                structured,
                ensure_ascii=False,
                default=str,
            )

        return ToolResult(
            tool_name=self.name,
            summary=f"{self.name} 调用成功。",
            content=text,
            evidence_items=[],
            metadata=(
                {"structured_content": structured}
                if structured is not None
                else {}
            ),
        )

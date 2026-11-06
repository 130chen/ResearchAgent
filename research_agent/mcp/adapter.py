from __future__ import annotations

import re
from typing import Any

import jsonschema

from research_agent.mcp.provider import MCPCallResult, MCPToolInfo, MCPToolProvider
from research_agent.runtime.contracts import Tool, ToolContext, ToolResult
from research_agent.runtime.errors import ToolExecutionError, ToolInputError

_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class MCPToolAdapter(Tool[Any]):
    """Exposes one remote MCP tool as a project Tool.

    Translation only: naming, JSON Schema validation, and ToolResult mapping.
    All protocol/transport/session concerns stay in MCPToolProvider - this
    adapter never touches mcp.Client directly.

    name/description/read_only/risk_level/tags are set per instance (not as
    class attributes) because each adapter wraps one dynamically discovered
    remote tool, unlike local tools where those are compile-time constants.
    """

    def __init__(self, provider: MCPToolProvider, server_name: str, tool_info: MCPToolInfo) -> None:
        self._provider = provider
        self._remote_name = tool_info.name
        self._schema: dict[str, object] = tool_info.input_schema or {"type": "object", "properties": {}}

        self.name = f"{server_name}__{tool_info.name}"
        self.description = tool_info.description or f"MCP tool {tool_info.name} from {server_name}"
        self.read_only = tool_info.read_only_hint if tool_info.read_only_hint is not None else True
        self.risk_level = "low" if self.read_only else "medium"
        self.tags = ("mcp", server_name)

        if not _NAME_PATTERN.match(self.name):
            raise ValueError(f"MCP tool name is not a valid function name: {self.name!r}")

    def input_schema(self) -> dict[str, object]:
        return self._schema

    def validate(self, raw_arguments: dict[str, object]) -> dict[str, object]:
        try:
            jsonschema.validate(raw_arguments, self._schema)
        except jsonschema.ValidationError as exc:
            raise ToolInputError(
                self.name,
                [{"loc": list(exc.path), "msg": exc.message, "type": "mcp_schema"}],
                raw_arguments,
            ) from exc
        return dict(raw_arguments)

    async def execute_async(self, ctx: ToolContext, args: dict[str, object]) -> ToolResult:
        result = await self._provider.call_tool(self._remote_name, args)
        return _to_tool_result(self.name, result)


def _to_tool_result(tool_name: str, result: MCPCallResult) -> ToolResult:
    if result.is_error:
        raise ToolExecutionError(
            tool_name,
            RuntimeError(result.content_text or "MCP tool returned an error"),
        )
    return ToolResult(
        tool_name=tool_name,
        summary=f"{tool_name} 调用成功。",
        content=result.content_text,
        evidence_items=[],
        metadata={"structured_content": result.structured_content} if result.structured_content else {},
    )

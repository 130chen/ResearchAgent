from __future__ import annotations

import asyncio

import pytest

from backend.research_agent.mcp.adapter import MCPToolAdapter
from backend.research_agent.mcp.provider import MCPCallResult, MCPToolInfo
from backend.research_agent.runtime.contracts import ToolContext
from backend.research_agent.runtime.errors import ToolExecutionError, ToolInputError
from backend.research_agent.runtime.registry import ToolRegistry
from backend.research_agent.tools.calculator.tool import CalculatorInput, CalculatorTool


class FakeMCPProvider:
    """Stands in for MCPToolProvider: no real SDK, no network.

    MCPToolAdapter only ever calls provider.call_tool(), so that is the only
    method this double needs to implement.
    """

    def __init__(self) -> None:
        self.server_name = "github"
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.next_result = MCPCallResult(
            content_text="ok",
            structured_content=None,
            is_error=False,
            content_blocks=[],
        )

    async def call_tool(self, name: str, arguments: dict[str, object] | None = None) -> MCPCallResult:
        self.calls.append((name, dict(arguments or {})))
        return self.next_result


def make_ctx() -> ToolContext:
    return ToolContext(db=None, request=None, build_context=None)  # type: ignore[arg-type]


def make_adapter(provider: FakeMCPProvider, *, name: str = "search_code") -> MCPToolAdapter:
    info = MCPToolInfo(
        name=name,
        description="Search code across repositories.",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        read_only_hint=True,
    )
    return MCPToolAdapter(provider, provider.server_name, info)


def test_adapter_name_is_namespaced_and_function_call_safe() -> None:
    provider = FakeMCPProvider()
    adapter = make_adapter(provider)

    assert adapter.name == "github__search_code"
    assert adapter.read_only is True
    assert adapter.risk_level == "low"


def test_adapter_rejects_a_remote_name_that_cannot_become_a_valid_function_name() -> None:
    provider = FakeMCPProvider()
    info = MCPToolInfo(name="weird name!", description="", input_schema={})

    with pytest.raises(ValueError):
        MCPToolAdapter(provider, provider.server_name, info)


def test_adapter_validate_rejects_missing_required_argument() -> None:
    provider = FakeMCPProvider()
    adapter = make_adapter(provider)

    with pytest.raises(ToolInputError) as exc_info:
        adapter.validate({})

    assert exc_info.value.details["tool_name"] == "github__search_code"


def test_adapter_execute_async_maps_success_to_tool_result() -> None:
    provider = FakeMCPProvider()
    provider.next_result = MCPCallResult(
        content_text="found 3 files",
        structured_content={"count": 3},
        is_error=False,
        content_blocks=[],
    )
    adapter = make_adapter(provider)

    result = asyncio.run(adapter.execute_async(make_ctx(), {"query": "mcp"}))

    assert result.tool_name == "github__search_code"
    assert result.content == "found 3 files"
    assert result.metadata["structured_content"] == {"count": 3}
    assert provider.calls == [("search_code", {"query": "mcp"})]


def test_adapter_execute_async_raises_on_mcp_error_result() -> None:
    provider = FakeMCPProvider()
    provider.next_result = MCPCallResult(
        content_text="rate limited",
        structured_content=None,
        is_error=True,
        content_blocks=[],
    )
    adapter = make_adapter(provider)

    with pytest.raises(ToolExecutionError):
        asyncio.run(adapter.execute_async(make_ctx(), {"query": "mcp"}))


def test_registry_executes_a_registered_mcp_adapter_end_to_end() -> None:
    provider = FakeMCPProvider()
    provider.next_result = MCPCallResult(
        content_text="hello",
        structured_content=None,
        is_error=False,
        content_blocks=[],
    )
    adapter = make_adapter(provider)
    registry = ToolRegistry()
    registry.register(adapter)

    result = asyncio.run(registry.execute("github__search_code", make_ctx(), {"query": "mcp"}))

    assert result.content == "hello"


def test_sync_local_tool_still_works_through_execute_async_default() -> None:
    """Tool.execute_async's default (asyncio.to_thread) must not change
    behavior for the 9 existing local tools - none of them were touched."""

    tool = CalculatorTool()
    args = CalculatorInput(expression="1 + 2 * 3")

    result = asyncio.run(tool.execute_async(make_ctx(), args))

    assert "7.0" in result.content

from __future__ import annotations

import asyncio

import pytest
from mcp.server.mcpserver import MCPServer

from backend.research_agent.mcp.provider import MCPProviderError, MCPToolProvider


def make_fake_github_server() -> MCPServer:
    """An in-process MCP server standing in for the real GitHub server.

    No network, no subprocess: Client() can talk to an MCPServer instance
    directly, so this exercises the real SDK handshake/list/call wire
    format instead of a hand-rolled double.
    """

    server = MCPServer("fake-github")

    @server.tool()
    def get_me() -> str:
        return "octocat"

    @server.tool()
    def search_repositories(query: str) -> str:
        if not query:
            raise ValueError("query must not be empty")
        return f"found 2 repositories matching {query!r}"

    return server


def make_provider() -> MCPToolProvider:
    server = make_fake_github_server()
    return MCPToolProvider(
        server_name="github",
        url="",  # unused: transport_override replaces the HTTP transport
        transport_override=server,
    )


def test_connect_populates_server_info_and_is_idempotent() -> None:
    async def run() -> None:
        provider = make_provider()
        assert provider.is_connected is False

        await provider.connect()
        try:
            assert provider.is_connected is True
            assert provider.protocol_version
            # a second connect() while already connected is a no-op, not a
            # reconnect - this is the "don't reconnect per call" contract.
            await provider.connect()
        finally:
            await provider.close()

        assert provider.is_connected is False

    asyncio.run(run())


def test_list_tools_returns_everything_the_fake_server_declared() -> None:
    async def run() -> list[str]:
        provider = make_provider()
        await provider.connect()
        try:
            tools = await provider.list_tools()
        finally:
            await provider.close()
        return sorted(tool.name for tool in tools)

    names = asyncio.run(run())
    assert names == ["get_me", "search_repositories"]


def test_call_tool_returns_text_content() -> None:
    async def run() -> str:
        provider = make_provider()
        await provider.connect()
        try:
            result = await provider.call_tool("get_me", {})
        finally:
            await provider.close()
        return result.content_text

    assert "octocat" in asyncio.run(run())


def test_call_tool_on_unconnected_provider_raises_provider_error() -> None:
    async def run() -> None:
        provider = make_provider()
        with pytest.raises(MCPProviderError):
            await provider.call_tool("get_me", {})

    asyncio.run(run())


def test_close_before_connect_is_a_safe_no_op() -> None:
    async def run() -> None:
        provider = make_provider()
        await provider.close()
        await provider.close()

    asyncio.run(run())

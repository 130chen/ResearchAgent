from __future__ import annotations

import asyncio
import json
from pathlib import Path

import backend.research_agent.mcp.bootstrap as bootstrap
from backend.research_agent.mcp.provider import MCPCallResult, MCPProviderError, MCPToolInfo
from backend.research_agent.runtime.registry import ToolRegistry


class FakeMCPProvider:
    """Stands in for MCPToolProvider in bootstrap orchestration tests.

    bootstrap.connect_and_register_all() only calls connect/list_tools/
    close/is_connected/server_name on whatever MCPToolProvider() returns,
    so that is all this double implements - no real network, no real SDK.
    """

    def __init__(self, *, server_name: str, url: str, headers=None, timeout_seconds=60.0, mode="auto", max_concurrent_calls=4) -> None:
        self.server_name = server_name
        self._connected = False
        self.closed = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def connect(self) -> None:
        if self.server_name == "broken":
            raise MCPProviderError("boom", server_name=self.server_name, operation="connect")
        self._connected = True

    async def list_tools(self) -> list[MCPToolInfo]:
        if self.server_name == "docs":
            return [
                MCPToolInfo(name="search", description="", input_schema={"type": "object", "properties": {}}),
                MCPToolInfo(name="fetch", description="", input_schema={"type": "object", "properties": {}}),
                MCPToolInfo(name="admin_delete", description="", input_schema={"type": "object", "properties": {}}),
            ]
        return []

    async def call_tool(self, name: str, arguments=None) -> MCPCallResult:
        return MCPCallResult(content_text="ok", structured_content=None, is_error=False, content_blocks=[])

    async def close(self) -> None:
        self.closed = True
        self._connected = False


def write_config(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "mcp_servers.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_two_independent_servers_register_under_their_own_namespace(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bootstrap, "MCPToolProvider", FakeMCPProvider)
    monkeypatch.setattr(bootstrap.settings, "mcp_enabled", True)
    config_path = write_config(
        tmp_path,
        {
            "mcpServers": {
                "docs": {"url": "https://example.invalid/docs", "tool_allowlist": ["search", "fetch"]},
                "notion": {"url": "https://example.invalid/notion"},
            }
        },
    )
    monkeypatch.setattr(bootstrap, "_resolve_config_path", lambda: config_path)

    registry = ToolRegistry()
    providers = asyncio.run(bootstrap.connect_and_register_all(registry))

    names = {tool.name for tool in registry.list_tools()}
    assert names == {"docs__search", "docs__fetch"}
    assert {p.server_name for p in providers} == {"docs", "notion"}
    # the allowlist kept admin_delete out, it never touched the registry
    assert "docs__admin_delete" not in names


def test_one_server_failing_to_connect_does_not_block_the_others(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bootstrap, "MCPToolProvider", FakeMCPProvider)
    monkeypatch.setattr(bootstrap.settings, "mcp_enabled", True)
    config_path = write_config(
        tmp_path,
        {
            "mcpServers": {
                "broken": {"url": "https://example.invalid/broken"},
                "docs": {"url": "https://example.invalid/docs"},
            }
        },
    )
    monkeypatch.setattr(bootstrap, "_resolve_config_path", lambda: config_path)

    registry = ToolRegistry()
    providers = asyncio.run(bootstrap.connect_and_register_all(registry))

    names = {tool.name for tool in registry.list_tools()}
    assert "docs__search" in names
    broken = next(p for p in providers if p.server_name == "broken")
    assert broken.is_connected is False


def test_disabled_server_is_skipped_entirely(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bootstrap, "MCPToolProvider", FakeMCPProvider)
    monkeypatch.setattr(bootstrap.settings, "mcp_enabled", True)
    config_path = write_config(
        tmp_path,
        {"mcpServers": {"docs": {"url": "https://example.invalid/docs", "enabled": False}}},
    )
    monkeypatch.setattr(bootstrap, "_resolve_config_path", lambda: config_path)

    providers = asyncio.run(bootstrap.connect_and_register_all(ToolRegistry()))

    assert providers == []


def test_server_with_unresolved_secret_is_skipped(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bootstrap, "MCPToolProvider", FakeMCPProvider)
    monkeypatch.setattr(bootstrap.settings, "mcp_enabled", True)
    config_path = write_config(
        tmp_path,
        {
            "mcpServers": {
                "docs": {"url": "https://example.invalid/docs", "headers": {"Authorization": "Bearer ${MISSING}"}}
            }
        },
    )
    monkeypatch.setattr(bootstrap, "_resolve_config_path", lambda: config_path)
    monkeypatch.delenv("MISSING", raising=False)

    providers = asyncio.run(bootstrap.connect_and_register_all(ToolRegistry()))

    assert providers == []


def test_mcp_globally_disabled_short_circuits_before_reading_config(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bootstrap, "MCPToolProvider", FakeMCPProvider)
    monkeypatch.setattr(bootstrap.settings, "mcp_enabled", False)
    config_path = write_config(tmp_path, {"mcpServers": {"docs": {"url": "https://example.invalid/docs"}}})
    monkeypatch.setattr(bootstrap, "_resolve_config_path", lambda: config_path)

    providers = asyncio.run(bootstrap.connect_and_register_all(ToolRegistry()))

    assert providers == []


def test_closing_all_providers_closes_each_one(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bootstrap, "MCPToolProvider", FakeMCPProvider)
    monkeypatch.setattr(bootstrap.settings, "mcp_enabled", True)
    config_path = write_config(
        tmp_path,
        {"mcpServers": {"docs": {"url": "https://example.invalid/docs"}, "notion": {"url": "https://example.invalid/notion"}}},
    )
    monkeypatch.setattr(bootstrap, "_resolve_config_path", lambda: config_path)

    providers = asyncio.run(bootstrap.connect_and_register_all(ToolRegistry()))

    async def close_all():
        for provider in providers:
            if provider.is_connected:
                await provider.close()

    asyncio.run(close_all())

    assert all(p.closed for p in providers)

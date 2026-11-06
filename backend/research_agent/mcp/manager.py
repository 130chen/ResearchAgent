
from __future__ import annotations

import asyncio
import logging
from contextlib import AsyncExitStack
from pathlib import Path

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from backend.research_agent.config import settings
from backend.research_agent.config.env_loader import PROJECT_ROOT
from backend.research_agent.mcp.config import (
    MCPServerSpec,
    load_mcp_server_specs,
)
from backend.research_agent.runtime.registry import ToolRegistry


logger = logging.getLogger("uvicorn.error")


def resolve_config_path() -> Path | None:
    configured = settings.mcp_servers_config_path.strip()

    if configured:
        path = Path(configured)

        if path.is_absolute():
            return path

        for base in (Path.cwd(), PROJECT_ROOT):
            candidate = base / path
            if candidate.is_file():
                return candidate

        return Path.cwd() / path

    for path in (
        Path.cwd() / "mcp_servers.json",
        PROJECT_ROOT / "mcp_servers.json",
    ):
        if path.is_file():
            return path

    return None


class MCPManager:
    """Manage multiple MCP servers and register their tools."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

        self.clients: dict[str, Client] = {}
        self._stacks: dict[str, AsyncExitStack] = {}
        self._timeouts: dict[str, float] = {}
        self._semaphores: dict[str, asyncio.Semaphore] = {}

    async def start(self) -> None:
        """Connect enabled servers and register their tools."""

        if not settings.mcp_enabled:
            return

        config_path = resolve_config_path()
        if config_path is None:
            logger.info("mcp_config_not_found")
            return

        try:
            specs = load_mcp_server_specs(
                config_path,
                default_timeout_seconds=(
                    settings.mcp_request_timeout_seconds
                ),
            )
        except (ValueError, OSError) as exc:
            logger.warning("mcp_config_failed error=%s", exc)
            return

        for spec in specs:
            if not spec.enabled:
                continue

            if spec.has_unresolved_secrets:
                logger.warning(
                    "mcp_missing_secret server=%s",
                    spec.name,
                )
                continue

            if spec.name in self.clients:
                logger.warning(
                    "mcp_duplicate_server server=%s",
                    spec.name,
                )
                continue

            await self._connect_server(spec)

    async def _connect_server(self, spec: MCPServerSpec) -> None:
        """Connect one server, discover and register its tools."""

        from backend.research_agent.mcp.adapter import MCPToolAdapter

        stack = AsyncExitStack()

        try:
            http_client = await stack.enter_async_context(
                httpx2.AsyncClient(
                    headers=spec.headers,
                    timeout=httpx2.Timeout(30.0, read=300.0),
                )
            )

            transport = streamable_http_client(
                spec.url,
                http_client=http_client,
            )

            client = await stack.enter_async_context(
                Client(transport, mode=spec.mode)
            )

            tools = []
            cursor = None

            while True:
                page = await client.list_tools(
                    cursor=cursor,
                    cache_mode="refresh",
                )

                tools.extend(page.tools)
                cursor = page.next_cursor

                if cursor is None:
                    break

        except Exception as exc:
            logger.warning(
                "mcp_connect_failed server=%s error=%s",
                spec.name,
                exc,
            )
            try:
                await stack.aclose()
            except Exception:
                logger.exception(
                    "mcp_cleanup_failed server=%s",
                    spec.name,
                )
            return

        # Keep the connection alive for future tool calls.
        self.clients[spec.name] = client
        self._stacks[spec.name] = stack
        self._timeouts[spec.name] = spec.timeout_seconds
        self._semaphores[spec.name] = asyncio.Semaphore(
            max(1, spec.max_concurrent_calls)
        )

        registered = 0

        for tool in tools:
            # Empty allowlist means no tools are exposed.
            if tool.name not in spec.tool_allowlist:
                continue

            try:
                adapter = MCPToolAdapter(
                    manager=self,
                    server_name=spec.name,
                    tool_info=tool,
                )

                self.registry.register(adapter)
                registered += 1

            except ValueError as exc:
                logger.warning(
                    "mcp_register_failed server=%s tool=%s error=%s",
                    spec.name,
                    tool.name,
                    exc,
                )

        logger.info(
            "mcp_connected server=%s tools=%s",
            spec.name,
            registered,
        )

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict | None = None,
    ):
        """Call a tool on the corresponding MCP server."""

        client = self.clients.get(server_name)

        if client is None:
            raise RuntimeError(
                f"MCP server not connected: {server_name}"
            )

        semaphore = self._semaphores[server_name]

        async with semaphore:
            return await client.call_tool(
                tool_name,
                arguments or {},
                read_timeout_seconds=self._timeouts[server_name],
            )

    async def close(self) -> None:
        """Close all MCP connections."""

        stacks = list(self._stacks.items())

        self.clients.clear()
        self._stacks.clear()
        self._timeouts.clear()
        self._semaphores.clear()

        for name, stack in reversed(stacks):
            try:
                await stack.aclose()
            except Exception:
                logger.exception(
                    "mcp_close_failed server=%s",
                    name,
                )

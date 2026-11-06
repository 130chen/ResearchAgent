from __future__ import annotations

import asyncio
import json
import logging
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client


logger = logging.getLogger("uvicorn.error")


class MCPProviderError(RuntimeError):
    def __init__(self, message: str, *, server_name: str, operation: str) -> None:
        super().__init__(message)
        self.server_name = server_name
        self.operation = operation


@dataclass(frozen=True)
class MCPToolInfo:
    name: str
    description: str
    input_schema: dict[str, object]
    read_only_hint: bool | None = None


@dataclass(frozen=True)
class MCPCallResult:
    content_text: str
    structured_content: dict[str, object] | None
    is_error: bool
    content_blocks: list[dict[str, object]]


class MCPToolProvider:
    """A long-lived, native-async MCP connection.

    No bridging thread: the HTTP client, the Streamable HTTP transport and
    the mcp.Client are all created on, and must be used from, the event loop
    that calls connect(). That is the FastAPI/uvicorn loop in this project,
    so connect()/close() belong in the app lifespan and call_tool() belongs
    inside the (now async) agent loop - never behind asyncio.run() or
    run_coroutine_threadsafe().

    A semaphore caps concurrent in-flight calls on the shared session, since
    this SDK version does not document the session as safe for unbounded
    concurrent requests.
    """

    def __init__(
        self,
        *,
        server_name: str,
        url: str,
        headers: dict[str, str] | None = None,
        timeout_seconds: float = 60.0,
        mode: str = "auto",
        max_concurrent_calls: int = 4,
        transport_override: Any = None,
    ) -> None:
        self.server_name = server_name
        self._url = url
        self._headers = dict(headers or {})
        self._timeout_seconds = timeout_seconds
        self._mode = mode
        self._semaphore = asyncio.Semaphore(max_concurrent_calls)
        # Test-only: an in-process mcp.server.mcpserver.MCPServer (or any
        # object Client() accepts) instead of a real HTTP connection. Never
        # set by production code - see backend/tests/test_mcp_provider.py.
        self._transport_override = transport_override

        self._stack: AsyncExitStack | None = None
        self._client: Client | None = None
        self._server_info = ""
        self._protocol_version = ""

    @property
    def server_info(self) -> str:
        return self._server_info

    @property
    def protocol_version(self) -> str:
        return self._protocol_version

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    async def __aenter__(self) -> MCPToolProvider:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def connect(self) -> None:
        if self._client is not None:
            return

        stack = AsyncExitStack()
        try:
            if self._transport_override is not None:
                client = await stack.enter_async_context(Client(self._transport_override, mode=self._mode))
            else:
                if not self._url.strip():
                    raise MCPProviderError(
                        f"{self.server_name}: MCP URL is empty",
                        server_name=self.server_name,
                        operation="connect",
                    )
                http_client = await stack.enter_async_context(
                    httpx2.AsyncClient(
                        headers=self._headers,
                        timeout=httpx2.Timeout(30.0, read=300.0),
                    )
                )
                transport = streamable_http_client(self._url, http_client=http_client)
                client = await stack.enter_async_context(Client(transport, mode=self._mode))
        except MCPProviderError:
            await stack.aclose()
            raise
        except Exception as exc:
            await stack.aclose()
            raise MCPProviderError(
                f"{self.server_name}: connect failed: {type(exc).__name__}: {exc}",
                server_name=self.server_name,
                operation="connect",
            ) from exc

        self._stack = stack
        self._client = client
        info = client.server_info
        self._server_info = str(info) if info is not None else ""
        self._protocol_version = client.protocol_version or ""

    async def list_tools(self) -> list[MCPToolInfo]:
        client = self._require_client()
        tools: list[MCPToolInfo] = []
        cursor: str | None = None
        async with self._semaphore:
            try:
                while True:
                    page = await client.list_tools(cursor=cursor, cache_mode="refresh")
                    tools.extend(_tool_info(tool) for tool in page.tools)
                    cursor = page.next_cursor
                    if cursor is None:
                        return tools
            except Exception as exc:
                raise MCPProviderError(
                    f"{self.server_name}: list_tools failed: {type(exc).__name__}: {exc}",
                    server_name=self.server_name,
                    operation="list_tools",
                ) from exc

    async def call_tool(self, name: str, arguments: dict[str, object] | None = None) -> MCPCallResult:
        client = self._require_client()
        async with self._semaphore:
            try:
                result = await client.call_tool(
                    name,
                    arguments or {},
                    read_timeout_seconds=self._timeout_seconds,
                )
            except Exception as exc:
                raise MCPProviderError(
                    f"{self.server_name}: call_tool({name}) failed: {type(exc).__name__}: {exc}",
                    server_name=self.server_name,
                    operation=f"call_tool({name})",
                ) from exc

        return _to_call_result(result)

    async def close(self) -> None:
        stack = self._stack
        self._stack = None
        self._client = None
        if stack is not None:
            try:
                await stack.aclose()
            except Exception as exc:  # pragma: no cover - best-effort cleanup
                logger.warning("mcp_close_failed server=%s error=%s", self.server_name, exc)

    def _require_client(self) -> Client:
        if self._client is None:
            raise MCPProviderError(
                f"{self.server_name}: provider is not connected",
                server_name=self.server_name,
                operation="require_client",
            )
        return self._client


def _tool_info(tool: Any) -> MCPToolInfo:
    annotations = getattr(tool, "annotations", None)
    return MCPToolInfo(
        name=tool.name,
        description=tool.description or "",
        input_schema=dict(tool.input_schema or {}),
        read_only_hint=getattr(annotations, "read_only_hint", None),
    )


def _to_call_result(result: Any) -> MCPCallResult:
    content = result.content or []
    blocks = [block.model_dump(mode="json", exclude_none=True) for block in content]
    text = "\n".join(
        block.text
        for block in content
        if getattr(block, "type", None) == "text" and getattr(block, "text", None)
    )
    structured = dict(result.structured_content) if result.structured_content is not None else None
    if not text and structured:
        text = json.dumps(structured, ensure_ascii=False, default=str)

    return MCPCallResult(
        content_text=text,
        structured_content=structured,
        is_error=bool(result.is_error),
        content_blocks=blocks,
    )

from __future__ import annotations

import logging

from research_agent.config import settings
from research_agent.mcp.adapter import MCPToolAdapter
from research_agent.mcp.provider import MCPProviderError, MCPToolProvider
from research_agent.runtime.registry import ToolRegistry


logger = logging.getLogger("uvicorn.error")


def build_github_mcp_provider() -> MCPToolProvider | None:
    """Build the GitHub MCP provider from settings, or None if it can't run.

    Returns None (never raises) when MCP/GitHub is disabled or there is no
    token - the app must still start and serve local tools either way.
    """

    if not (settings.mcp_enabled and settings.mcp_github_enabled):
        return None
    if not settings.github_personal_access_token:
        logger.warning("mcp_github_disabled reason=missing_token")
        return None

    return MCPToolProvider(
        server_name="github",
        url=settings.mcp_github_url or "https://api.githubcopilot.com/mcp/",
        headers={
            "Authorization": f"Bearer {settings.github_personal_access_token}",
            "X-MCP-Readonly": "true",
        },
        timeout_seconds=settings.mcp_request_timeout_seconds,
    )


async def register_mcp_tools(
    registry: ToolRegistry,
    provider: MCPToolProvider,
    *,
    allowlist: frozenset[str],
) -> int:
    """Connect one MCP provider and register its allow-listed tools.

    Never raises: a broken or unreachable MCP server degrades to "no MCP
    tools" instead of blocking app startup, because local tools must keep
    working regardless of GitHub's availability.
    """

    try:
        await provider.connect()
        remote_tools = await provider.list_tools()
    except MCPProviderError as exc:
        logger.warning("mcp_provider_unavailable server=%s error=%s", provider.server_name, exc)
        return 0

    registered = 0
    for info in remote_tools:
        if allowlist and info.name not in allowlist:
            continue
        try:
            registry.register(MCPToolAdapter(provider, provider.server_name, info))
        except ValueError as exc:
            logger.warning("mcp_tool_registration_failed tool=%s error=%s", info.name, exc)
            continue
        registered += 1
    return registered

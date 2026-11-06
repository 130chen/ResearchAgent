from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("uvicorn.error")

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass(frozen=True)
class MCPServerSpec:

    name: str
    url: str
    enabled: bool = True
    headers: dict[str, str] = field(default_factory=dict)
    tool_allowlist: frozenset[str] = frozenset()
    timeout_seconds: float = 60.0
    mode: str = "auto"
    max_concurrent_calls: int = 4

    @property
    def has_unresolved_secrets(self) -> bool:
        """True if an env var the config referenced (${VAR}) was not set."""
        return any("${" in value for value in self.headers.values())


def _interpolate(value: str, *, os_environ: dict[str, str]) -> str:
    """Replace ${VAR} with os.environ[VAR]; leaves ${VAR} as-is if unset."""

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        resolved = os_environ.get(var_name)
        if resolved is None:
            logger.warning("mcp_config_env_var_missing var=%s", var_name)
            return match.group(0)
        return resolved

    return _ENV_VAR_PATTERN.sub(_replace, value)


def _parse_entry(
    name: str,
    entry: dict[str, object],
    *,
    default_timeout_seconds: float,
    os_environ: dict[str, str],
) -> MCPServerSpec:
    server_name = str(entry.get("name", name)).strip()
    if not server_name:
        raise ValueError("server entry is missing a name")
    url = str(entry.get("url", "")).strip()
    if not url:
        raise ValueError(f"server {server_name!r} is missing url")

    raw_headers = entry.get("headers", {})
    if not isinstance(raw_headers, dict):
        raise TypeError(f"server {server_name!r}: headers must be an object")

    return MCPServerSpec(
        name=server_name,
        url=_interpolate(url, os_environ=os_environ),
        enabled=bool(entry.get("enabled", True)),
        headers={
            str(key): _interpolate(str(value), os_environ=os_environ)
            for key, value in raw_headers.items()
        },
        tool_allowlist=frozenset(str(t) for t in entry.get("tool_allowlist", [])),
        timeout_seconds=float(entry.get("timeout_seconds", default_timeout_seconds)),
        mode=str(entry.get("mode", "auto")),
        max_concurrent_calls=int(entry.get("max_concurrent_calls", 4)),
    )


def load_mcp_server_specs(
    config_path: Path,
    *,
    default_timeout_seconds: float = 60.0,
    os_environ: dict[str, str] | None = None,
) -> list[MCPServerSpec]:
    """Load MCP server definitions from a JSON config file.

    Shape (mirrors Claude Code's .mcp.json / Codex's [mcp_servers.*]):

        {"mcpServers": {"github": {"url": "...", "headers": {...}}}}

    Secrets never go in the file - header values interpolate ${VAR} from
    the environment, same convention as the project's own .env loading.

    Missing file -> no servers (MCP stays fully optional). One malformed
    entry is skipped and logged; it does not take down the others.
    """

    env = os_environ if os_environ is not None else dict(os.environ)

    if not config_path.is_file():
        return []

    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("mcp_config_unreadable path=%s error=%s", config_path, exc)
        return []

    entries = raw.get("mcpServers", raw) if isinstance(raw, dict) else raw
    if isinstance(entries, dict):
        items = list(entries.items())
    elif isinstance(entries, list):
        items = [(str(item.get("name", "")), item) for item in entries if isinstance(item, dict)]
    else:
        logger.warning("mcp_config_invalid_shape path=%s", config_path)
        return []

    specs: list[MCPServerSpec] = []
    for name, entry in items:
        if not isinstance(entry, dict):
            logger.warning("mcp_config_entry_invalid server=%s error=entry is not an object", name)
            continue
        try:
            specs.append(
                _parse_entry(
                    name,
                    entry,
                    default_timeout_seconds=default_timeout_seconds,
                    os_environ=env,
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("mcp_config_entry_invalid server=%s error=%s", name, exc)
    return specs

from __future__ import annotations

import json
from pathlib import Path

from backend.research_agent.mcp.config import load_mcp_server_specs


def write_config(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "mcp_servers.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_missing_file_returns_no_servers(tmp_path: Path) -> None:
    specs = load_mcp_server_specs(tmp_path / "does_not_exist.json")
    assert specs == []


def test_dict_shaped_config_interpolates_env_vars(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        {
            "mcpServers": {
                "github": {
                    "url": "https://example.invalid/mcp",
                    "headers": {"Authorization": "Bearer ${FAKE_TOKEN}"},
                    "tool_allowlist": ["get_me"],
                }
            }
        },
    )

    specs = load_mcp_server_specs(path, os_environ={"FAKE_TOKEN": "secret-123"})

    assert len(specs) == 1
    spec = specs[0]
    assert spec.name == "github"
    assert spec.headers["Authorization"] == "Bearer secret-123"
    assert spec.tool_allowlist == frozenset({"get_me"})
    assert spec.has_unresolved_secrets is False


def test_list_shaped_config_is_also_accepted(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        {"mcpServers": [{"name": "docs", "url": "https://example.invalid/docs"}]},
    )

    specs = load_mcp_server_specs(path, os_environ={})

    assert [s.name for s in specs] == ["docs"]


def test_missing_env_var_leaves_placeholder_and_flags_unresolved(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        {"mcpServers": {"github": {"url": "https://example.invalid", "headers": {"Authorization": "Bearer ${MISSING_TOKEN}"}}}},
    )

    specs = load_mcp_server_specs(path, os_environ={})

    assert specs[0].has_unresolved_secrets is True
    assert "${MISSING_TOKEN}" in specs[0].headers["Authorization"]


def test_one_malformed_entry_does_not_break_the_others(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        {
            "mcpServers": {
                "broken": {"headers": {}},  # missing required url
                "docs": {"url": "https://example.invalid/docs"},
            }
        },
    )

    specs = load_mcp_server_specs(path, os_environ={})

    assert [s.name for s in specs] == ["docs"]


def test_enabled_flag_and_defaults_are_read() -> None:
    from backend.research_agent.mcp.config import _parse_entry

    spec = _parse_entry(
        "docs",
        {"url": "https://example.invalid/docs", "enabled": False},
        default_timeout_seconds=42.0,
        os_environ={},
    )

    assert spec.enabled is False
    assert spec.timeout_seconds == 42.0
    assert spec.mode == "auto"
    assert spec.max_concurrent_calls == 4

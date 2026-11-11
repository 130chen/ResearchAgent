from __future__ import annotations

import os

# These tests only exercise tool registration and input validation.
# The empty key only stops anything in the import graph from calling a live LLM.
os.environ["LLM_API_KEY"] = ""

import pytest

from backend.research_agent.runtime.bootstrap import build_tool_registry
from backend.research_agent.runtime.errors import ToolInputError
from backend.research_agent.runtime.providers import OpenAICompatibleProvider


EXPECTED_TOOLS = {
    "asset_list",
    "calculator",
    "local_rag_search",
    "memory_read",
    "memory_write",
    "public_web_search",
    "read_file",
    "todo_create",
    "todo_list",
    "weather_lookup",
}


def test_runtime_registry_contains_every_tool() -> None:
    names = {tool.name for tool in build_tool_registry().list_tools()}

    assert names == EXPECTED_TOOLS


def test_agent_catalog_uses_pydantic_json_schema() -> None:
    calculator = build_tool_registry().get("calculator")
    schema = calculator.input_schema()

    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert "expression" in schema["properties"]
    assert schema["required"] == ["expression"]


def test_extra_arguments_are_rejected() -> None:
    registry = build_tool_registry()

    with pytest.raises(ToolInputError) as exc_info:
        registry.validate(
            "calculator",
            {"expression": "1 + 1", "unexpected": "value"},
        )

    assert exc_info.value.details["tool_name"] == "calculator"
    assert exc_info.value.details["errors"]


def test_todo_priority_enum_is_validated() -> None:
    registry = build_tool_registry()

    with pytest.raises(ToolInputError):
        registry.validate("todo_create", {"title": "读论文", "priority": "urgent"})


def test_provider_exports_schemas_for_every_tool() -> None:
    provider = OpenAICompatibleProvider(
        api_base="https://example.invalid",
        api_key="test",
        model="test-model",
    )

    payload = provider.to_tools(build_tool_registry().list_tools())
    names = {item["function"]["name"] for item in payload}

    assert names == EXPECTED_TOOLS
    assert all(item["function"]["parameters"]["type"] == "object" for item in payload)

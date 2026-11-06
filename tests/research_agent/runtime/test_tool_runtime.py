from __future__ import annotations

import asyncio
import os

os.environ["VECTOR_STORE_PROVIDER"] = "stub"
os.environ["EMBEDDING_PROVIDER"] = "stub"
os.environ["LLM_PROVIDER"] = "stub"
os.environ["LLM_API_KEY"] = ""

import pytest

from backend.research_agent.agent.schemas import AgentDecision
from backend.research_agent.agent.tools import agent_tool_registry, execute_agent_tool
from backend.research_agent.context.models import TurnScopedRequest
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
    "todo_create",
    "todo_list",
    "weather_lookup",
}


def make_request(query: str = "1 + 2 * 3 等于多少？") -> TurnScopedRequest:
    return TurnScopedRequest(
        project_id="proj-tool-runtime",
        session_id="sess-tool-runtime",
        sequence_id=1,
        user_query=query,
    )


def test_runtime_registry_contains_every_tool() -> None:
    names = {tool.name for tool in build_tool_registry().list_tools()}

    assert names == EXPECTED_TOOLS
    assert set(agent_tool_registry()) == EXPECTED_TOOLS


def test_agent_catalog_uses_pydantic_json_schema() -> None:
    calculator = agent_tool_registry()["calculator"]

    assert calculator.input_schema["type"] == "object"
    assert calculator.input_schema["additionalProperties"] is False
    assert "expression" in calculator.input_schema["properties"]
    assert calculator.input_schema["required"] == ["expression"]


def test_every_tool_is_grouped_under_a_skill() -> None:
    specs = agent_tool_registry()

    assert all(spec.skill for spec in specs.values())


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


def test_text_json_executor_uses_the_runtime_registry() -> None:
    observation = asyncio.run(
        execute_agent_tool(
            None,
            make_request(),
            None,
            AgentDecision(
                thought="需要算术计算",
                action="calculator",
                arguments={"expression": "1 + 2 * 3"},
            ),
        )
    )

    assert observation.tool_name == "calculator"
    assert "7.0" in observation.content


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

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

os.environ["VECTOR_STORE_PROVIDER"] = "stub"
os.environ["EMBEDDING_PROVIDER"] = "stub"
os.environ["LLM_PROVIDER"] = "stub"
os.environ["LLM_API_KEY"] = ""

from backend.research_agent.actions import research as research_actions
from backend.research_agent.agent.loop_native import execute_agent_plan
from backend.research_agent.agent.tools import agent_tool_registry
from backend.research_agent.context.db_models import Asset
from backend.research_agent.context.models import TurnScopedRequest
from backend.research_agent.rag.vector_store import reset_vector_store
from backend.research_agent.runtime.bootstrap import build_tool_registry
from backend.research_agent.runtime.contracts import ToolContext
from backend.research_agent.runtime.models import AssistantTurn, ToolCall
from backend.research_agent.tools.local_rag_search.tool import (
    LocalRagSearchInput,
    LocalRagSearchTool,
)


class _FakeScalars:
    def __init__(self, items: list[Asset]) -> None:
        self._items = items

    def all(self) -> list[Asset]:
        return list(self._items)


class _FakeDb:
    def __init__(self, assets: list[Asset]) -> None:
        self._assets = assets

    def scalars(self, _statement: object) -> _FakeScalars:
        return _FakeScalars(self._assets)


class _FakeChatProvider:
    def __init__(self, query: str) -> None:
        self._query = query
        self.rounds = 0

    def to_tools(self, tools: list[object]) -> list[dict[str, object]]:
        return []

    async def complete(self, messages: list[dict[str, object]], tools: list[dict[str, object]]) -> AssistantTurn:
        self.rounds += 1
        if self.rounds == 1:
            return AssistantTurn(
                content="先检索本地知识库。",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="local_rag_search",
                        arguments={"query": self._query},
                        raw_arguments=json.dumps({"query": self._query}, ensure_ascii=False),
                    )
                ],
            )
        return AssistantTurn(content="DeepSC 依靠语义编码保持句子语义 [C1]。", tool_calls=[])

    def assistant_message(self, turn: AssistantTurn) -> dict[str, object]:
        return {"role": "assistant", "content": turn.content}

    def tool_message(self, tool_call_id: str, content: str) -> dict[str, object]:
        return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


def make_request(query: str) -> TurnScopedRequest:
    return TurnScopedRequest(
        project_id="proj-agent-rag",
        session_id="sess-agent-rag",
        sequence_id=1,
        user_query=query,
    )


def make_asset() -> Asset:
    return Asset(
        id="asset-agent-rag",
        title="语义通信总览",
        asset_type="note",
        content=(
            "## 语义通信目标\n\n"
            "语义通信关注传输含义、意图和任务相关信息，允许省略冗余比特，"
            "只要接收端能够恢复意义并完成任务。\n\n"
            "## 低信噪比鲁棒性\n\n"
            "DeepSC 通过语义编码和上下文表示，在低 SNR 和噪声信道下优先保持句子语义。"
        ),
    )


def test_rag_is_registered_as_agent_tool_in_both_registries() -> None:
    native_names = {tool.name for tool in build_tool_registry().list_tools()}
    catalog_names = set(agent_tool_registry())

    assert "local_rag_search" in native_names
    assert "local_rag_search" in catalog_names


def test_local_rag_tool_returns_evidence_for_agent() -> None:
    reset_vector_store()
    ctx = ToolContext(
        db=_FakeDb([make_asset()]),
        request=make_request("低信噪比时 DeepSC 为什么还能保住句子意思？"),
        build_context=None,  # type: ignore[arg-type] - retrieval does not use it
    )

    result = LocalRagSearchTool().execute(
        ctx,
        LocalRagSearchInput(query="低信噪比时 DeepSC 为什么还能保住句子意思？"),
    )

    assert result.tool_name == "local_rag_search"
    assert result.evidence_items
    assert result.metadata["search_queries"]
    assert "[C1]" in result.content


def test_native_agent_loop_can_call_the_rag_tool() -> None:
    reset_vector_store()
    request = make_request("低信噪比时 DeepSC 为什么还能保住句子意思？")
    provider = _FakeChatProvider(request.user_query)

    plan, retrieval, answer = asyncio.run(
        execute_agent_plan(
            _FakeDb([make_asset()]),
            request,
            SimpleNamespace(packed_context="test context"),  # type: ignore[arg-type]
            provider=provider,
        )
    )

    assert provider.rounds == 2
    assert [step.title for step in plan.execution_trace] == [
        "Agent action: local_rag_search",
        "Observation: local_rag_search",
        "Agent final answer",
    ]
    assert retrieval.evidence_items
    assert answer.citations
    assert answer.citations[0].label == "C1"


def test_run_research_delegates_to_the_agent(monkeypatch) -> None:
    sentinel = object()

    async def fake_run_agent_research(db, request):
        return sentinel

    monkeypatch.setattr(
        research_actions,
        "run_agent_research",
        fake_run_agent_research,
    )

    result = asyncio.run(research_actions.run_research(None, make_request("测试")))
    assert result is sentinel


def test_stream_research_events_delegates_to_the_agent_stream(monkeypatch) -> None:
    async def fake_stream_agent_events(db, request):
        yield {"type": "plan"}

    monkeypatch.setattr(research_actions, "stream_agent_events", fake_stream_agent_events)

    async def collect():
        return [
            event
            async for event in research_actions.stream_research_events(None, make_request("测试"))
        ]

    events = asyncio.run(collect())

    assert events == [{"type": "plan"}]

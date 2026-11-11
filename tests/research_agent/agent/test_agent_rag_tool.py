from __future__ import annotations

import asyncio
import json
import os

os.environ["DATABASE_URL"] = "sqlite:///./backend/data/researchAgent2/agent_rag_tool_test.db"
# The empty key only stops anything in the import graph from calling a live LLM.
os.environ["LLM_API_KEY"] = ""

import pytest  # noqa: E402

import backend.research_agent.rag.retrieval as retrieval_module  # noqa: E402
from backend.research_agent.agent.loop import _execute_tool_loop  # noqa: E402
from backend.research_agent.context.db_models import Asset  # noqa: E402
from backend.research_agent.context.models import TurnScopedRequest  # noqa: E402
from backend.research_agent.rag.vector_store import (  # noqa: E402
    filter_chunks,
    lexical_overlap_search,
    searchable_chunks,
)
from backend.research_agent.runtime.bootstrap import build_tool_registry  # noqa: E402
from backend.research_agent.runtime.contracts import ToolContext  # noqa: E402
from backend.research_agent.runtime.models import AssistantTurn, ToolCall  # noqa: E402
from backend.research_agent.tools.local_rag_search.tool import (  # noqa: E402
    LocalRagSearchInput,
    LocalRagSearchTool,
)


class _FakeVectorStore:
    """Test double for the Qdrant store, used only to isolate the agent/tool wiring.

    It ranks the corpus the caller passes in by token overlap, so these unit tests
    run without Qdrant or BGE model weights. It is deliberately not a production
    provider: any test that claims real retrieval quality must use the real
    BGE-M3 + Qdrant + reranker chain.
    """

    def ensure_collection(self) -> None:
        return None

    def upsert_chunks(self, chunks: list[dict[str, str]]) -> None:
        return None

    def search(
        self,
        query: str,
        limit: int,
        asset_ids: list[str],
        chunks: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        corpus = searchable_chunks(filter_chunks(chunks, asset_ids))
        return lexical_overlap_search(corpus, query, limit)


@pytest.fixture
def fake_vector_store(monkeypatch: pytest.MonkeyPatch) -> _FakeVectorStore:
    store = _FakeVectorStore()
    # `retrieval` imports the factory by name, so patch it where it is looked up.
    monkeypatch.setattr(retrieval_module, "get_vector_store", lambda: store)
    return store


class _FakeScalars:
    def __init__(self, items: list[Asset]) -> None:
        self._items = items

    def all(self) -> list[Asset]:
        return list(self._items)


class _FakeDb:
    def __init__(self, assets: list[Asset]) -> None:
        self._assets = assets

    async def scalars(self, _statement: object) -> _FakeScalars:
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


def test_rag_is_registered_as_agent_tool() -> None:
    native_names = {tool.name for tool in build_tool_registry().list_tools()}

    assert "local_rag_search" in native_names


def test_local_rag_tool_returns_evidence_for_agent(fake_vector_store: _FakeVectorStore) -> None:
    ctx = ToolContext(
        db=_FakeDb([make_asset()]),
        request=make_request("低信噪比时 DeepSC 为什么还能保住句子意思？"),
    )

    result = asyncio.run(
        LocalRagSearchTool().execute_async(
            ctx,
            LocalRagSearchInput(query="低信噪比时 DeepSC 为什么还能保住句子意思？"),
        )
    )

    assert result.tool_name == "local_rag_search"
    assert result.evidence_items
    assert result.metadata["search_queries"]
    assert "[C1]" in result.content


def test_native_agent_loop_can_call_the_rag_tool(fake_vector_store: _FakeVectorStore) -> None:
    request = make_request("低信噪比时 DeepSC 为什么还能保住句子意思？")
    provider = _FakeChatProvider(request.user_query)

    plan, retrieval, answer = asyncio.run(
        _execute_tool_loop(
            _FakeDb([make_asset()]),
            request,
            messages=[{"role": "user", "content": request.user_query}],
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

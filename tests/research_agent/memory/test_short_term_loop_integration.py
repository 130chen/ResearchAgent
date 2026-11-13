"""Turn-level integration: transcript persistence and pre-model compaction.

These drive the real ``run_agent`` lifecycle with a scripted provider, so they
cover the wiring rather than the unit pieces:

* the user message and the final answer land in ``short_term_messages``;
* the next turn reloads that transcript as history;
* when the context is at the trigger line, compaction happens *before* the
  model call and the compacted raw messages stop being sent.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("LLM_API_KEY", "")

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

import backend.research_agent.agent.loop as loop_module
from backend.research_agent.agent.loop import run_agent
from backend.research_agent.config import settings
from backend.research_agent.context.db import Base
from backend.research_agent.context.db_models import ChatSession, Project, ShortTermMessage
from backend.research_agent.context.models import TurnScopedRequest
from backend.research_agent.memory import compactor as compactor_module
from backend.research_agent.memory.short_term import SUMMARY_FACTS
from backend.research_agent.memory.short_term_store import ShortTermStore
from backend.research_agent.runtime.models import AssistantTurn
from backend.research_agent.runtime.registry import ToolRegistry

PROJECT_ID = "proj-integration"
SESSION_ID = "sess-integration"


class _RecordingProvider:
    """Returns one final answer; records every transcript it is shown."""

    instances: list["_RecordingProvider"] = []

    def __init__(self, **_kwargs) -> None:
        self.seen: list[list[dict]] = []
        _RecordingProvider.instances.append(self)

    def to_tools(self, tools):
        return []

    async def complete(self, messages, tools):
        self.seen.append([dict(message) for message in messages])
        return AssistantTurn(content="已完成本轮任务。", tool_calls=[])

    def assistant_message(self, turn):
        return {"role": "assistant", "content": turn.content}

    def tool_message(self, tool_call_id, content):
        return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


@pytest.fixture
async def db(tmp_path) -> AsyncSession:
    from backend.research_agent.context import db_models  # noqa: F401

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path.as_posix()}/it.db")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    async with factory() as session:
        session.add(Project(id=PROJECT_ID, title="集成测试"))
        session.add(ChatSession(id=SESSION_ID, project_id=PROJECT_ID, title="会话"))
        await session.commit()
        yield session
    await engine.dispose()


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch):
    _RecordingProvider.instances = []
    registry = ToolRegistry()
    monkeypatch.setattr(loop_module, "get_tool_registry", lambda: registry)
    monkeypatch.setattr(loop_module, "OpenAICompatibleProvider", _RecordingProvider)
    monkeypatch.setattr(
        loop_module, "start_long_term_memory_maintenance", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(compactor_module, "compaction_llm_available", lambda: False)
    monkeypatch.setattr(settings, "short_term_model_context_limit", 10**6)


def _request(query: str, sequence_id: int) -> TurnScopedRequest:
    return TurnScopedRequest(
        project_id=PROJECT_ID,
        session_id=SESSION_ID,
        sequence_id=sequence_id,
        user_query=query,
    )


async def _run(db: AsyncSession, query: str, sequence_id: int) -> None:
    events = [event async for event in run_agent(db, _request(query, sequence_id))]
    assert events[-1]["type"] == "complete"


async def test_turn_messages_are_persisted_for_the_next_turn(db: AsyncSession) -> None:
    await _run(db, "第一轮问题", 1)

    rows = await ShortTermStore(db).list_messages(SESSION_ID)
    contents = [row.content for row in rows]

    assert contents == ["第一轮问题", "已完成本轮任务。"]

    # The second turn is shown the first turn as history.
    await _run(db, "第二轮问题", 2)
    shown = _RecordingProvider.instances[-1].seen[0]
    shown_text = "\n".join(str(item.get("content") or "") for item in shown)

    assert "第一轮问题" in shown_text
    assert "已完成本轮任务。" in shown_text
    assert shown[-1]["content"] == "第二轮问题"
    assert all("_st_" not in key for message in shown for key in message)


async def test_compaction_runs_before_the_model_call(db: AsyncSession, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 150)
    monkeypatch.setattr(settings, "short_term_compaction_buffer", 0)
    monkeypatch.setattr(settings, "short_term_recent_min_messages", 2)
    monkeypatch.setattr(settings, "short_term_recent_token_budget", 200)

    calls: list[dict] = []

    def fake_compact(payload):
        calls.append(payload)
        return {
            "滚动摘要": {SUMMARY_FACTS: ["第一轮已确认的事实"]},
            "固定保留状态": {"当前任务目标": "第一轮问题"},
            "失效条目": {},
        }

    monkeypatch.setattr(compactor_module, "llm_compact_short_term", fake_compact)
    monkeypatch.setattr(compactor_module, "compaction_llm_available", lambda: True)

    await _run(db, "第一轮问题 " + "填充 " * 300, 1)
    await _run(db, "第二轮问题 " + "填充 " * 300, 2)

    assert calls, "the pre-model check must compact once the line is crossed"

    shown = _RecordingProvider.instances[-1].seen[0]
    block = "\n".join(str(item.get("content") or "") for item in shown)
    assert "第一轮已确认的事实" in block
    assert "固定保留状态" in block
    assert shown[0]["role"] == "system"
    assert shown[-1]["content"].startswith("第二轮问题")

    # Old raw rows were deleted once their summary was persisted.
    rows = await ShortTermStore(db).list_messages(SESSION_ID)
    assert all("第一轮问题" not in row.content for row in rows)
    state = await ShortTermStore(db).get_state(SESSION_ID)
    assert state is not None
    assert state.compacted_through_seq > 0


async def test_no_compaction_below_the_line(db: AsyncSession) -> None:
    calls: list[dict] = []

    def fake_compact(payload):  # pragma: no cover - must not be called
        calls.append(payload)
        return {}

    import backend.research_agent.memory.compactor as module

    original = module.llm_compact_short_term
    module.llm_compact_short_term = fake_compact
    try:
        await _run(db, "短问题", 1)
    finally:
        module.llm_compact_short_term = original

    assert calls == []


async def test_context_payload_records_the_short_term_block(db: AsyncSession, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 150)
    monkeypatch.setattr(settings, "short_term_compaction_buffer", 0)
    monkeypatch.setattr(settings, "short_term_recent_min_messages", 2)
    monkeypatch.setattr(settings, "short_term_recent_token_budget", 200)
    monkeypatch.setattr(compactor_module, "compaction_llm_available", lambda: True)
    monkeypatch.setattr(
        compactor_module,
        "llm_compact_short_term",
        lambda payload: {
            "滚动摘要": {SUMMARY_FACTS: ["历史事实"]},
            "固定保留状态": {"当前任务目标": "任务"},
            "失效条目": {},
        },
    )

    await _run(db, "第一轮 " + "填充 " * 200, 1)
    await _run(db, "第二轮 " + "填充 " * 200, 2)

    history = await ShortTermStore(db).list_messages(SESSION_ID)
    # Compaction did not remove the turn currently in flight.
    assert any("第二轮" in row.content for row in history)

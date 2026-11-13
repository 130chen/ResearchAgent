"""Short-term memory compaction, exercised without a live LLM or Qdrant.

Invariants under test:

* trigger line is model-context minus 13000 and varies per model;
* recent raw messages are never compressed first;
* pinned state survives repeated compaction, is only dropped on explicit
  evidence, and is restored when a model answer omits it;
* large tool output / logs / file bodies are lightened, not copied verbatim;
* a failed or malformed compaction leaves the source messages in place;
* an oversized rolling summary is re-compressed;
* final order is system -> pinned -> summary -> recent raw -> current user.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("LLM_API_KEY", "")

import pytest
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

import backend.research_agent.memory.compactor as compactor_module
from backend.research_agent.config import settings
from backend.research_agent.context.db import Base
from backend.research_agent.context.db_models import (
    ChatSession,
    Project,
    SessionShortTermState,
    ShortTermMessage,
)
from backend.research_agent.memory.compactor import (
    COMPACTION_BUFFER,
    ShortTermCompactor,
    compaction_trigger,
    resolve_model_context_limit,
    select_recent_start,
)
from backend.research_agent.memory.short_term import (
    PINNED_CONSTRAINTS,
    PINNED_DECISIONS,
    PINNED_ERRORS,
    PINNED_GOAL,
    PINNED_OPEN_ITEMS,
    PINNED_REQUIREMENTS,
    SUMMARY_COMPLETED,
    SUMMARY_FACTS,
    PinnedState,
    RollingSummary,
    is_short_term_block,
    lighten_tool_content,
    lighten_tool_output,
    messages_token_count,
    parse_compaction_payload,
    seed_pinned_from_query,
    strip_internal_keys,
)
from backend.research_agent.memory.short_term_store import (
    ShortTermRuntime,
    ShortTermStore,
)

PROJECT_ID = "proj-short-term"
SESSION_ID = "sess-short-term"
MODEL_LIMIT = 128_000
TRIGGER = MODEL_LIMIT - COMPACTION_BUFFER


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def db(tmp_path) -> AsyncSession:
    from backend.research_agent.context import db_models  # noqa: F401

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path.as_posix()}/st.db")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    async with factory() as session:
        session.add(Project(id=PROJECT_ID, title="短期记忆"))
        session.add(ChatSession(id=SESSION_ID, project_id=PROJECT_ID, title="会话"))
        await session.commit()
        yield session
    await engine.dispose()


@pytest.fixture(autouse=True)
def no_live_llm(monkeypatch: pytest.MonkeyPatch):
    # Every test that wants model output patches these explicitly.
    monkeypatch.setattr(compactor_module, "compaction_llm_available", lambda: False)
    monkeypatch.setattr(settings, "short_term_compaction_enabled", True)
    monkeypatch.setattr(settings, "short_term_model_context_limit", MODEL_LIMIT)
    monkeypatch.setattr(settings, "short_term_compaction_buffer", COMPACTION_BUFFER)
    monkeypatch.setattr(settings, "short_term_recent_min_messages", 4)
    monkeypatch.setattr(settings, "short_term_recent_token_budget", 400)
    monkeypatch.setattr(settings, "short_term_summary_max_tokens", 1200)
    monkeypatch.setattr(settings, "short_term_pinned_max_tokens", 1200)


def fake_llm(monkeypatch: pytest.MonkeyPatch, responses: list[object]) -> dict[str, list]:
    calls: dict[str, list] = {"compaction": [], "summary": []}
    queue = list(responses)

    def compact(payload):
        calls["compaction"].append(payload)
        return queue.pop(0) if queue else {}

    def resummarize(payload):
        calls["summary"].append(payload)
        return {"滚动摘要": {"重要事实": ["压缩后的事实"]}}

    monkeypatch.setattr(compactor_module, "compaction_llm_available", lambda: True)
    monkeypatch.setattr(compactor_module, "llm_compact_short_term", compact)
    monkeypatch.setattr(compactor_module, "llm_resummarize_rolling_summary", resummarize)
    return calls


def model_payload(*, summary=None, pinned=None, invalidated=None) -> dict:
    return {
        "滚动摘要": summary or {},
        "固定保留状态": pinned or {},
        "失效条目": invalidated or {},
    }


def big(text: str, repeat: int) -> str:
    return " ".join([text] * repeat)


def conversation(turns: int, *, body: str = "alpha beta gamma delta") -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": "你是研究助手。"}]
    seq = 1
    for index in range(turns):
        messages.append(
            {"role": "user", "content": f"第{index}问 {big(body, 40)}", "_st_seq": seq}
        )
        seq += 1
        messages.append(
            {"role": "assistant", "content": f"第{index}答 {big(body, 40)}", "_st_seq": seq}
        )
        seq += 1
    return messages


async def seed_transcript(
    db: AsyncSession,
    messages: list[dict],
    *,
    start_seq: int = 1,
) -> None:
    store = ShortTermStore(db)
    for index, message in enumerate(messages):
        db.add(
            ShortTermMessage(
                id=f"stm-seed-{start_seq + index}",
                project_id=PROJECT_ID,
                session_id=SESSION_ID,
                seq=start_seq + index,
                role=str(message["role"]),
                content=str(message["content"]),
                meta_payload={},
            )
        )
    await db.flush()


async def build_compactor(db: AsyncSession) -> ShortTermCompactor:
    compactor = ShortTermCompactor(
        session_id=SESSION_ID,
        project_id=PROJECT_ID,
        store=ShortTermStore(db),
    )
    await compactor.load_state()
    return compactor


async def stored_state(db: AsyncSession) -> SessionShortTermState | None:
    return await ShortTermStore(db).get_state(SESSION_ID)


async def stored_messages(db: AsyncSession) -> list[ShortTermMessage]:
    return await ShortTermStore(db).list_messages(SESSION_ID)


# ---------------------------------------------------------------------------
# Trigger arithmetic
# ---------------------------------------------------------------------------


def test_trigger_is_context_limit_minus_13000(monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 0)
    assert COMPACTION_BUFFER == 13000
    assert resolve_model_context_limit("deepseek-chat") == 128_000
    assert compaction_trigger("deepseek-chat") == 115_000
    assert compaction_trigger("gpt-4.1") == 1_047_576 - 13_000


def test_trigger_varies_with_model_capacity(monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 0)
    small = compaction_trigger("qwen-32k")
    assert resolve_model_context_limit("qwen-32k") == 128_000
    assert small == 115_000

    big = compaction_trigger("claude-sonnet")
    assert resolve_model_context_limit("claude-sonnet") == 200_000
    assert big == 187_000
    assert big != small


def test_trigger_below_limit_does_not_compact_above_it_does(monkeypatch) -> None:
    compactor = ShortTermCompactor(session_id=SESSION_ID, project_id=PROJECT_ID)

    below = [{"role": "user", "content": "short message"}]
    assert compactor.needs_compaction(below) is False

    monkeypatch.setattr(settings, "short_term_recent_token_budget", 10**9)
    huge = [{"role": "user", "content": "x " * (TRIGGER + 100)}]
    assert messages_token_count(huge) >= compactor.trigger_tokens
    assert compactor.needs_compaction(huge) is True


def test_compaction_disabled_by_setting(monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_compaction_enabled", False)
    compactor = ShortTermCompactor(session_id=SESSION_ID, project_id=PROJECT_ID)
    huge = [{"role": "user", "content": "x " * (TRIGGER + 100)}]

    assert compactor.needs_compaction(huge) is False


# ---------------------------------------------------------------------------
# Selection: recent raw messages are never the first thing compressed
# ---------------------------------------------------------------------------

KEEP_MESSAGE = "第9问 这是本轮必须保留的原始消息"


def latest_conversation(turns: int = 10) -> list[dict]:
    messages = conversation(turns)
    messages.append({"role": "user", "content": KEEP_MESSAGE})
    return messages


def test_recent_messages_are_kept_verbatim(monkeypatch) -> None:
    messages = conversation(12)
    cut = select_recent_start(messages)
    kept = messages[cut:]

    assert cut > 1, "the oldest messages must be the ones selected for compaction"
    assert any(item["role"] == "user" for item in kept)
    assert messages[-1] in kept
    assert messages[-2] in kept
    # Minimum completeness: at least the configured tail survives.
    assert len(kept) >= settings.short_term_recent_min_messages


def test_selection_starts_at_current_turn(monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_recent_token_budget", 200)
    messages = conversation(3)
    messages.append({"role": "user", "content": "当前问题"})
    for index in range(6):
        messages.append({"role": "assistant", "content": f"当前回答片段{index} " + "tok " * 60})

    cut = select_recent_start(messages)

    # The current turn starts at the last user message; the budget alone would
    # have cut inside it, so selection must pull back to that boundary.
    last_user = max(
        index for index, message in enumerate(messages) if message["role"] == "user"
    )
    assert cut == last_user
    assert messages[cut]["content"] == "当前问题"


def test_tool_call_and_result_are_not_split() -> None:
    messages: list[dict] = [{"role": "system", "content": "sys"}]
    for index in range(6):
        messages.append({"role": "user", "content": f"u{index} " + "tok " * 80})
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call-{index}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"call-{index}", "content": "out " * 80})

    cut = select_recent_start(messages)

    assert messages[cut]["role"] != "tool"
    if cut > 0 and messages[cut - 1].get("role") == "assistant":
        assert not messages[cut - 1].get("tool_calls")


def test_system_prompt_is_never_selected_as_history() -> None:
    messages = [
        {"role": "system", "content": "system prompt " + "tok " * 200},
        {"role": "system", "content": "memory block"},
        {"role": "user", "content": "old question " + "tok " * 400},
        {"role": "assistant", "content": "old answer " + "tok " * 400},
        {"role": "user", "content": "current question"},
        {"role": "assistant", "content": "current answer"},
    ]

    cut = select_recent_start(messages, budget=10, minimum=2)

    # Never below the protected system prefix (and the tail turn pulls it further).
    assert cut >= 2
    assert messages[cut]["role"] != "system"


# ---------------------------------------------------------------------------
# Compaction: summary + pinned state, persisted before deletion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_compaction_persists_state_before_deleting_messages(db, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 120)
    messages = latest_conversation()
    await seed_transcript(db, messages[1:], start_seq=1)
    fake_llm(
        monkeypatch,
        [
            model_payload(
                summary={SUMMARY_FACTS: ["项目使用 SQLite"], SUMMARY_COMPLETED: ["读取配置"]},
                pinned={
                    PINNED_GOAL: "重构短期记忆压缩",
                    PINNED_REQUIREMENTS: ["本次只修改短期记忆压缩"],
                    PINNED_CONSTRAINTS: ["不能修改长期记忆逻辑"],
                },
            )
        ],
    )

    compactor = await build_compactor(db)
    before_rows = await stored_messages(db)
    result = await compactor.compact_if_needed(messages, user_query="当前问题")

    assert result.triggered is True
    assert result.applied is True
    assert result.compacted_count > 0

    state = await stored_state(db)
    assert state is not None
    assert state.compacted_through_seq > 0
    assert state.pinned_state[PINNED_GOAL] == "重构短期记忆压缩"
    assert state.rolling_summary[SUMMARY_FACTS]

    after_rows = await stored_messages(db)
    assert len(after_rows) < len(before_rows)
    assert all(row.seq > state.compacted_through_seq for row in after_rows)

    # The tail survives verbatim, including the current turn.
    kept_contents = [message["content"] for message in result.messages]
    assert KEEP_MESSAGE in kept_contents
    assert result.context_tokens_after < result.context_tokens_before


@pytest.mark.asyncio
async def test_compaction_failure_keeps_source_messages(db, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 120)
    messages = latest_conversation()
    await seed_transcript(db, messages[1:], start_seq=1)

    def boom(payload):
        raise RuntimeError("network down")

    monkeypatch.setattr(compactor_module, "compaction_llm_available", lambda: True)
    monkeypatch.setattr(compactor_module, "llm_compact_short_term", boom)

    compactor = await build_compactor(db)
    before_rows = await stored_messages(db)
    result = await compactor.compact_if_needed(messages, user_query="当前问题")

    assert result.applied is False
    assert result.error
    assert len(await stored_messages(db)) == len(before_rows)
    assert await stored_state(db) is None


@pytest.mark.asyncio
async def test_malformed_payload_is_rejected_and_nothing_is_deleted(db, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 120)
    messages = latest_conversation()
    await seed_transcript(db, messages[1:], start_seq=1)
    fake_llm(monkeypatch, [["not", "an", "object"]])

    compactor = await build_compactor(db)
    before_rows = await stored_messages(db)
    result = await compactor.compact_if_needed(messages)

    assert result.applied is False
    assert result.error == "invalid_compaction_payload"
    assert len(await stored_messages(db)) == len(before_rows)


@pytest.mark.asyncio
async def test_not_triggered_does_not_call_llm(db, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 10**6)
    messages = latest_conversation(2)
    await seed_transcript(db, messages[1:], start_seq=1)
    calls = fake_llm(monkeypatch, [])

    compactor = await build_compactor(db)
    result = await compactor.compact_if_needed(messages)

    assert result.triggered is False
    assert result.messages == messages
    assert calls["compaction"] == []


# ---------------------------------------------------------------------------
# Pinned state: survival, explicit override, completeness restore
# ---------------------------------------------------------------------------


def pinned_first() -> dict:
    return {
        PINNED_GOAL: "重构短期记忆压缩",
        PINNED_REQUIREMENTS: ["本次只修改短期记忆压缩，不修改长期记忆"],
        PINNED_DECISIONS: ["短期压缩与长期记忆抽取完全解耦"],
        PINNED_CONSTRAINTS: ["不能修改长期记忆逻辑"],
        PINNED_OPEN_ITEMS: ["补齐压缩失败回退测试"],
        PINNED_ERRORS: ["读取配置文件时报 FileNotFoundError"],
    }


async def compact_once(
    compactor: ShortTermCompactor,
    monkeypatch,
    *,
    messages: list[dict],
    payload: dict,
    query: str = "当前问题",
) -> "CompactionResult":
    fake_llm(monkeypatch, [payload])
    result = await compactor.compact_if_needed(messages, user_query=query)
    assert result.applied is True
    return result


@pytest.mark.asyncio
async def test_pinned_state_survives_repeated_compaction(db, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 120)
    monkeypatch.setattr(settings, "short_term_compaction_buffer", 0)
    first_messages = latest_conversation()
    await seed_transcript(db, first_messages[1:], start_seq=1)
    compactor = await build_compactor(db)

    first = await compact_once(compactor, monkeypatch, messages=first_messages, payload=model_payload(pinned=pinned_first()))
    assert first.pinned.goal == "重构短期记忆压缩"
    assert first.pinned.requirements

    # A later turn compresses more history; the model returns only the goal.
    later = conversation(10)
    second = await compact_once(
        compactor,
        monkeypatch,
        messages=[{"role": "system", "content": "你是研究助手。"}, *later[1:]],
        payload=model_payload(pinned={PINNED_GOAL: "重构短期记忆压缩"}),
    )

    assert second.pinned.goal == "重构短期记忆压缩"
    assert second.pinned.requirements == ["本次只修改短期记忆压缩，不修改长期记忆"]
    assert second.pinned.decisions == ["短期压缩与长期记忆抽取完全解耦"]
    assert second.pinned.constraints == ["不能修改长期记忆逻辑"]
    assert second.pinned.open_items == ["补齐压缩失败回退测试"]
    assert second.pinned.errors == ["读取配置文件时报 FileNotFoundError"]


@pytest.mark.asyncio
async def test_completeness_check_restores_omitted_pinned_entries(db, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 120)
    monkeypatch.setattr(settings, "short_term_compaction_buffer", 0)
    first_messages = latest_conversation()
    await seed_transcript(db, first_messages[1:], start_seq=1)
    compactor = await build_compactor(db)

    await compact_once(compactor, monkeypatch, messages=first_messages, payload=model_payload(pinned=pinned_first()))

    # A sloppy model answer drops constraints/open items without saying they are gone.
    second = await compact_once(
        compactor,
        monkeypatch,
        messages=[{"role": "system", "content": "你是研究助手。"}, *conversation(10)[1:]],
        payload=model_payload(pinned={PINNED_GOAL: "重构短期记忆压缩"}),
    )

    assert "不能修改长期记忆逻辑" in second.pinned.constraints
    assert "补齐压缩失败回退测试" in second.pinned.open_items
    assert "读取配置文件时报 FileNotFoundError" in second.pinned.errors


@pytest.mark.asyncio
async def test_explicit_override_replaces_old_decision(db, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 120)
    monkeypatch.setattr(settings, "short_term_compaction_buffer", 0)
    first_messages = latest_conversation()
    await seed_transcript(db, first_messages[1:], start_seq=1)
    compactor = await build_compactor(db)

    await compact_once(compactor, monkeypatch, messages=first_messages, payload=model_payload(pinned=pinned_first()))

    second = await compact_once(
        compactor,
        monkeypatch,
        messages=[{"role": "system", "content": "你是研究助手。"}, *conversation(10)[1:]],
        payload=model_payload(
            pinned={
                PINNED_GOAL: "重构短期记忆压缩",
                PINNED_DECISIONS: ["短期压缩可以联动长期记忆"],
                PINNED_CONSTRAINTS: ["数据库已改为 PostgreSQL，统一使用 PostgreSQL"],
            },
            invalidated={
                PINNED_DECISIONS: ["短期压缩与长期记忆抽取完全解耦"],
                PINNED_CONSTRAINTS: ["不能修改长期记忆逻辑"],
            },
        ),
    )

    assert second.pinned.decisions == ["短期压缩可以联动长期记忆"]
    assert second.pinned.constraints == ["数据库已改为 PostgreSQL，统一使用 PostgreSQL"]
    # Untouched fields still survive the explicit override.
    assert second.pinned.requirements == ["本次只修改短期记忆压缩，不修改长期记忆"]


@pytest.mark.asyncio
async def test_completed_item_leaves_open_items(db, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 120)
    monkeypatch.setattr(settings, "short_term_compaction_buffer", 0)
    first_messages = latest_conversation()
    await seed_transcript(db, first_messages[1:], start_seq=1)
    compactor = await build_compactor(db)

    first = await compact_once(compactor, monkeypatch, messages=first_messages, payload=model_payload(pinned=pinned_first()))
    assert "补齐压缩失败回退测试" in first.pinned.open_items

    second = await compact_once(
        compactor,
        monkeypatch,
        messages=[{"role": "system", "content": "你是研究助手。"}, *conversation(10)[1:]],
        payload=model_payload(
            summary={SUMMARY_COMPLETED: ["补齐压缩失败回退测试"]},
            pinned={PINNED_GOAL: "重构短期记忆压缩"},
        ),
    )

    assert "补齐压缩失败回退测试" not in second.pinned.open_items
    assert any("补齐压缩失败回退测试" in item for item in second.summary.completed)


def test_seeded_requirement_survives_without_llm() -> None:
    state = seed_pinned_from_query(
        PinnedState(),
        "这次只改短期记忆压缩，不要动长期记忆。另外顺便看看代码。",
    )

    assert state.goal.startswith("这次只改短期记忆压缩")
    assert any("不要动长期记忆" in item for item in state.requirements)
    assert all("顺便看看代码" not in item for item in state.requirements)


# ---------------------------------------------------------------------------
# Tool-aware lightening
# ---------------------------------------------------------------------------

LOG_LINE = "2026-11-13 10:00:01 INFO worker heartbeat ok"
ERROR_LINE = "2026-11-13 10:00:02 ERROR upload failed: connection reset by peer"


def test_large_tool_output_is_lightened() -> None:
    body = "\n".join([LOG_LINE] * 400 + [ERROR_LINE])
    raw = json.dumps({"ok": False, "summary": "上传失败", "output": body}, ensure_ascii=False)

    lightened = lighten_tool_content(raw)

    assert len(lightened) < len(raw) / 2
    assert "connection reset by peer" in lightened
    assert "上传失败" in lightened


def test_logs_do_not_enter_summary_verbatim() -> None:
    body = "\n".join([LOG_LINE] * 300)
    lightened = lighten_tool_output(body, tool_name="read_file")

    assert LOG_LINE not in lightened
    assert "300" in lightened  # the line count is kept as the reference
    assert len(lightened) < 200


def test_error_log_lines_are_kept_as_key_conclusions() -> None:
    body = "\n".join([LOG_LINE] * 200 + [ERROR_LINE])
    lightened = lighten_tool_output(body, tool_name="run_command")

    assert "connection reset by peer" in lightened
    assert LOG_LINE not in lightened


def test_file_body_does_not_stay_in_full() -> None:
    body = "path/to/module.py\n" + "\n".join(f"line {i}: some filler text" for i in range(500))
    body += "\ndef build_registry():\n    return ToolRegistry()\n"

    lightened = lighten_tool_output(body, tool_name="read_file")

    assert "line 250: some filler text" not in lightened
    assert "def build_registry()" in lightened
    assert "path/to/module.py" in lightened


def test_lightened_tool_message_survives_in_context(db, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 400)
    messages = conversation(2)
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                }
            ],
        }
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": json.dumps({"ok": True, "output": "\n".join([LOG_LINE] * 500)}),
        }
    )
    messages.append({"role": "user", "content": "继续"})

    compactor = ShortTermCompactor(session_id=SESSION_ID, project_id=PROJECT_ID)
    result = compactor._degrade(messages)

    assert result, "a large tool payload must be lightened"
    tool_messages = [item for item in result if item.get("role") == "tool"]
    assert tool_messages
    assert LOG_LINE not in tool_messages[0]["content"]


# ---------------------------------------------------------------------------
# Rolling summary: growth and re-compression
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_oversized_summary_is_recompressed(db, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 120)
    monkeypatch.setattr(settings, "short_term_summary_max_tokens", 30)
    messages = latest_conversation()
    await seed_transcript(db, messages[1:], start_seq=1)

    huge = {SUMMARY_FACTS: [f"事实{i} " + "细节 " * 40 for i in range(8)]}
    calls = fake_llm(monkeypatch, [model_payload(summary=huge)])

    compactor = await build_compactor(db)
    result = await compactor.compact_if_needed(messages)

    assert result.applied is True
    assert calls["summary"], "an oversized summary must trigger re-compression"
    assert result.summary.token_estimate() <= settings.short_term_summary_max_tokens


# ---------------------------------------------------------------------------
# Final ordering / duplication
# ---------------------------------------------------------------------------

BLOCK_ORDER = ["固定保留状态", "结构化滚动摘要"]


def test_compose_places_pinned_before_summary_before_recent() -> None:
    compactor = ShortTermCompactor(session_id=SESSION_ID, project_id=PROJECT_ID)
    compactor.pinned = seed_pinned_from_query(PinnedState(), "这次只改短期记忆压缩")
    compactor.summary = RollingSummary(facts=["历史事实"])

    messages = [
        {"role": "system", "content": "系统提示词"},
        {"role": "user", "content": "最近问题"},
        {"role": "assistant", "content": "最近回答"},
        {"role": "user", "content": "当前用户消息"},
    ]
    composed = compactor.compose(messages)
    contents = [str(item["content"]) for item in composed]

    assert contents[0] == "系统提示词"
    # Pinned state and rolling summary share one system block placed after the
    # system prompt and before the recent raw messages.
    block_index = next(i for i, text in enumerate(contents) if is_short_term_block({"content": text}))
    assert block_index == 1
    block = contents[block_index]
    assert block.index("固定保留状态") < block.index("结构化滚动摘要")
    assert contents.index("最近问题") > block_index
    assert contents[-1] == "当前用户消息"


def test_compose_moves_pinned_above_tool_output() -> None:
    compactor = ShortTermCompactor(session_id=SESSION_ID, project_id=PROJECT_ID)
    compactor.pinned = seed_pinned_from_query(PinnedState(), "必须保留这条要求")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "tool out"},
    ]
    composed = compactor.compose(messages)

    contents = [str(item["content"]) for item in composed]
    assert contents[0] == "sys"
    assert is_short_term_block({"content": contents[1]})
    assert contents.index("tool out") > 1


def test_composed_block_is_not_duplicated() -> None:
    compactor = ShortTermCompactor(session_id=SESSION_ID, project_id=PROJECT_ID)
    compactor.summary = RollingSummary(facts=["历史事实"])
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]

    once = compactor.compose(messages)
    twice = compactor.compose(once)

    assert sum(1 for item in twice if is_short_term_block(item)) == 1
    assert len(twice) == len(once)


@pytest.mark.asyncio
async def test_compacted_messages_do_not_reappear(db, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 120)
    monkeypatch.setattr(settings, "short_term_compaction_buffer", 0)
    messages = latest_conversation()
    await seed_transcript(db, messages[1:], start_seq=1)
    compactor = await build_compactor(db)

    result = await compact_once(
        compactor,
        monkeypatch,
        messages=messages,
        payload=model_payload(summary={SUMMARY_FACTS: ["早期事实"]}),
    )
    composed = ShortTermCompactor(
        session_id=SESSION_ID,
        project_id=PROJECT_ID,
        pinned=result.pinned,
        summary=result.summary,
    ).compose(result.messages)
    rendered = "\n".join(str(item["content"]) for item in composed)

    assert "第0问" not in rendered, "compacted raw messages must not re-enter context"
    assert "早期事实" in rendered
    assert KEEP_MESSAGE in rendered


# ---------------------------------------------------------------------------
# Runtime facade: transcript persistence + post-tool re-check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_runtime_persists_transcript_and_reloads(db) -> None:
    runtime = ShortTermRuntime(db, PROJECT_ID, SESSION_ID)

    await runtime.append("user", "第一个问题")
    await runtime.append("assistant", "第一个回答")
    await runtime.append("tool", "工具输出", tool_call_id="call-1")

    reloaded = await ShortTermRuntime(db, PROJECT_ID, SESSION_ID).load_history()

    assert [item["role"] for item in reloaded] == ["user", "assistant", "tool"]
    assert reloaded[-1]["tool_call_id"] == "call-1"
    assert all("_st_seq" in item for item in reloaded)


@pytest.mark.asyncio
async def test_post_tool_check_compacts_when_output_pushes_over_line(db, monkeypatch) -> None:
    monkeypatch.setattr(settings, "short_term_model_context_limit", 200)
    fake_llm(monkeypatch, [model_payload(summary={SUMMARY_FACTS: ["工具结论"]})])

    compactor = await build_compactor(db)
    messages = conversation(4)
    assert compactor.needs_compaction(messages) is True

    # Simulates the check the loop performs again after a large tool result.
    result = await compactor.compact_if_needed(messages)

    assert result.applied is True
    assert result.context_tokens_after < result.context_tokens_before


def test_internal_keys_are_not_sent_to_the_model() -> None:
    messages = [{"role": "user", "content": "q", "_st_seq": 3, "_st_meta": {"a": 1}}]

    assert strip_internal_keys(messages) == [{"role": "user", "content": "q"}]


def test_compaction_call_carries_previous_pinned_state(db, monkeypatch) -> None:
    compactor = ShortTermCompactor(
        session_id=SESSION_ID,
        project_id=PROJECT_ID,
        pinned=PinnedState(
            goal="重构短期记忆压缩",
            decisions=["短期压缩与长期记忆抽取完全解耦"],
        ),
    )
    calls = fake_llm(monkeypatch, [model_payload(pinned={PINNED_GOAL: "重构短期记忆压缩"})])
    monkeypatch.setattr(settings, "short_term_model_context_limit", 120)

    asyncio_run = __import__("asyncio").run
    asyncio_run(compactor.compact_if_needed(latest_conversation()))

    payload = calls["compaction"][0]
    assert payload["固定保留状态（压缩前）"][PINNED_DECISIONS] == [
        "短期压缩与长期记忆抽取完全解耦"
    ]


def test_payload_parser_accepts_partial_results() -> None:
    parsed = parse_compaction_payload({"滚动摘要": {SUMMARY_FACTS: ["唯一事实"]}})

    assert parsed.usable is True
    assert parsed.summary is not None
    assert parsed.pinned is None, "a missing pinned block must be carried forward, not invented"


def test_payload_parser_matches_chinese_keys_only() -> None:
    parsed = parse_compaction_payload(
        {
            "滚动摘要": {SUMMARY_FACTS: ["f"]},
            "固定保留状态": {PINNED_GOAL: "g"},
            "失效条目": {PINNED_ERRORS: ["old error"]},
        }
    )

    assert parsed.pinned is not None
    assert parsed.pinned.goal == "g"
    assert parsed.invalidated[PINNED_ERRORS] == ["old error"]


def test_compaction_does_not_touch_long_term_memory_tables() -> None:
    """The compactor's imports must not reach episodic/semantic/vector code."""

    import backend.research_agent.memory.compactor as module

    source = module.__doc__ or ""
    assert "episodic" in source or "long-term" in source
    for forbidden in ("MemoryConsolidator", "EpisodicMemoryItem", "SemanticMemoryFact"):
        assert not hasattr(module, forbidden)

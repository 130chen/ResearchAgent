"""Execution trace, replay and fork, exercised against a real (SQLite) session.

These tests drive the real agent lifecycle (``run_agent``) with a scripted chat
provider and one side-effecting test tool, then read the trace back and replay
or fork it.  The point is the invariants the feature promises:

* every step lands in ``agent_events`` with a contiguous ``sequence_no``;
* the state that drives the loop is checkpointed at tool results / answers;
* a replay from a checkpoint does **not** repeat a non-read-only side effect;
* a fork opens its own session and leaves the source run/session untouched;
* a refused replay or fork raises without writing anything to the source run.
"""

from __future__ import annotations

import json
import os

os.environ["DATABASE_URL"] = "sqlite:///./backend/data/researchAgent2/agent_time_travel_test.db"
# The empty key only stops anything in the import graph from calling a live LLM.
os.environ["LLM_API_KEY"] = ""

import pytest  # noqa: E402
from pydantic import Field  # noqa: E402
from sqlalchemy.ext.asyncio import (  # noqa: E402
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

import backend.research_agent.agent.loop as loop_module  # noqa: E402
from backend.research_agent.actions.services import (  # noqa: E402
    create_pending_run,
    list_child_runs,
)
from backend.research_agent.agent.loop import run_agent  # noqa: E402
from backend.research_agent.context.db import Base  # noqa: E402
from backend.research_agent.context.db_models import (  # noqa: E402
    ChatSession,
    Project,
    ResearchRun,
)
from backend.research_agent.context.models import TurnScopedRequest  # noqa: E402
from backend.research_agent.runs.operations import (  # noqa: E402
    get_run_event,
    list_run_events,
)
from backend.research_agent.runs.time_travel import (  # noqa: E402
    TimeTravelError,
    fork_run,
    replay_run,
)
from backend.research_agent.runs.trace import (  # noqa: E402
    EVENT_FINAL_ANSWER,
    EVENT_LLM_REQUEST,
    EVENT_LLM_RESPONSE,
    EVENT_RESUME,
    EVENT_TOOL_CALL,
    EVENT_TOOL_RESULT,
    EVENT_USER_MESSAGE,
    AgentTraceRecorder,
    TraceEventDraft,
    make_idempotency_key,
    redact,
)
from backend.research_agent.runtime.contracts import (  # noqa: E402
    Tool,
    ToolContext,
    ToolInput,
    ToolResult,
)
from backend.research_agent.runtime.models import AssistantTurn, ToolCall  # noqa: E402
from backend.research_agent.runtime.registry import ToolRegistry  # noqa: E402

PROJECT_ID = "proj-time-travel"
SESSION_ID = "sess-time-travel"


# ---------------------------------------------------------------------------
# Test doubles: a side-effecting tool and a scripted chat provider
# ---------------------------------------------------------------------------


class _CounterInput(ToolInput):
    label: str = Field(min_length=1, max_length=40)


class _CountingWriteTool(Tool[_CounterInput]):
    """A non-read-only tool that counts how often it actually executes.

    It stands in for a real side effect (writing memory, creating a todo): the
    count is the proof that a replay reused the recorded result instead of
    performing the action a second time.
    """

    name = "counter_write"
    description = "记录一次写入副作用（测试替身），用于验证重放不会重复执行。"
    input_model = _CounterInput
    read_only = False

    def __init__(self, counter: dict[str, int]) -> None:
        self._counter = counter

    def execute(self, ctx: ToolContext, args: _CounterInput) -> ToolResult:
        self._counter["runs"] += 1
        return ToolResult(
            tool_name=self.name,
            summary=f"记录 {args.label}",
            content=f"wrote:{args.label}",
            metadata={"label": args.label},
        )


class _ScriptedProvider:
    """Round 1 asks for the side-effecting tool, round 2 answers."""

    def __init__(self) -> None:
        self.rounds = 0

    def to_tools(self, tools: list[object]) -> list[dict[str, object]]:
        return []

    async def complete(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
    ) -> AssistantTurn:
        self.rounds += 1
        if self.rounds == 1:
            arguments = {"label": "alpha"}
            return AssistantTurn(
                content="先记录一次副作用。",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="counter_write",
                        arguments=arguments,
                        raw_arguments=json.dumps(arguments, ensure_ascii=False),
                    )
                ],
                usage={"prompt_tokens": 10, "completion_tokens": 4},
            )
        return AssistantTurn(
            content="已根据写入结果给出结论。",
            tool_calls=[],
            usage={"prompt_tokens": 12, "completion_tokens": 8},
        )

    def assistant_message(self, turn: AssistantTurn) -> dict[str, object]:
        return {"role": "assistant", "content": turn.content}

    def tool_message(self, tool_call_id: str, content: str) -> dict[str, object]:
        return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def db(tmp_path) -> AsyncSession:
    from backend.research_agent.context import db_models  # noqa: F401  registers tables

    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path.as_posix()}/time_travel.db"
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(
        bind=engine,
        expire_on_commit=False,
        autoflush=False,
    )
    async with session_factory() as session:
        yield session
    await engine.dispose()


@pytest.fixture
def side_effect_counter() -> dict[str, int]:
    return {"runs": 0}


@pytest.fixture
def tool_registry(
    monkeypatch: pytest.MonkeyPatch,
    side_effect_counter: dict[str, int],
) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(_CountingWriteTool(side_effect_counter))
    # The loop looks the registry up through the module global, so patch there.
    monkeypatch.setattr(loop_module, "get_tool_registry", lambda: registry)
    # Long-term memory maintenance spawns its own session in the background;
    # it has no bearing on the trace and would outlive the test.
    monkeypatch.setattr(
        loop_module,
        "start_long_term_memory_maintenance",
        lambda *args, **kwargs: None,
    )
    return registry


@pytest.fixture
def providers(monkeypatch: pytest.MonkeyPatch) -> list[_ScriptedProvider]:
    created: list[_ScriptedProvider] = []

    def factory(**_kwargs: object) -> _ScriptedProvider:
        provider = _ScriptedProvider()
        created.append(provider)
        return provider

    # Every run builds its own provider through this callable; keep them all so
    # a test can assert how many rounds each run took.
    monkeypatch.setattr(loop_module, "OpenAICompatibleProvider", factory)
    return created


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _seed(db: AsyncSession) -> tuple[Project, ChatSession]:
    project = Project(id=PROJECT_ID, title="时间旅行测试项目")
    session = ChatSession(id=SESSION_ID, project_id=project.id, title="新会话")
    db.add_all([project, session])
    await db.commit()
    return project, session


def _request(session_id: str, query: str, *, sequence_id: int = 1) -> TurnScopedRequest:
    return TurnScopedRequest(
        project_id=PROJECT_ID,
        session_id=session_id,
        sequence_id=sequence_id,
        user_query=query,
    )


async def _drain(stream) -> list[dict[str, object]]:
    return [event async for event in stream]


async def _completed_run(
    db: AsyncSession,
    providers: list[_ScriptedProvider],
) -> tuple[ResearchRun, list]:
    """Run one full turn and return the persisted run plus its events."""

    events = await _drain(run_agent(db, _request(SESSION_ID, "把 alpha 记下来并给出结论")))
    assert events[-1]["type"] == "complete"

    run_id = events[-1]["run"]["id"]
    run = await db.get(ResearchRun, run_id)
    assert run is not None
    return run, await list_run_events(db, run_id)


# ---------------------------------------------------------------------------
# Trace recording
# ---------------------------------------------------------------------------


async def test_run_agent_records_events_with_checkpoints(
    db: AsyncSession,
    tool_registry: ToolRegistry,
    side_effect_counter: dict[str, int],
    providers: list[_ScriptedProvider],
) -> None:
    await _seed(db)

    run, stored = await _completed_run(db, providers)

    assert run.status == "completed"
    assert run.origin == "user"
    assert run.parent_run_id is None
    assert side_effect_counter["runs"] == 1

    types = [event.event_type for event in stored]
    for expected in (
        EVENT_USER_MESSAGE,
        EVENT_LLM_REQUEST,
        EVENT_LLM_RESPONSE,
        EVENT_TOOL_CALL,
        EVENT_TOOL_RESULT,
        EVENT_FINAL_ANSWER,
        "AGENT_DECISION",
        "MEMORY_WRITE",
        "RUN_COMPLETED",
    ):
        assert expected in types, expected

    # Sequence numbers are contiguous from 1, so the timeline has no holes.
    assert [event.sequence_no for event in stored] == list(range(1, len(stored) + 1))

    tool_call = next(event for event in stored if event.event_type == EVENT_TOOL_CALL)
    tool_result = next(event for event in stored if event.event_type == EVENT_TOOL_RESULT)

    # A side-effecting call is marked as such and keyed for idempotent replay.
    assert tool_result.metadata["read_only"] is False
    assert tool_result.metadata["replayed"] is False
    assert tool_result.metadata["idempotency_key"] == make_idempotency_key(
        run.id,
        "counter_write",
        {"label": "alpha"},
    )
    assert tool_result.parent_event_id == tool_call.event_id
    assert tool_result.has_checkpoint is True

    final_answer = next(event for event in stored if event.event_type == EVENT_FINAL_ANSWER)
    assert final_answer.has_checkpoint is True

    llm_response = next(event for event in stored if event.event_type == EVENT_LLM_RESPONSE)
    assert llm_response.token_usage["prompt_tokens"] == 10

    # The first checkpoint is the turn's starting state, not a later step.
    user_message = next(event for event in stored if event.event_type == EVENT_USER_MESSAGE)
    assert user_message.has_checkpoint is True
    assert stored[0].event_id == user_message.event_id


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


async def test_replay_reuses_recorded_side_effect(
    db: AsyncSession,
    tool_registry: ToolRegistry,
    side_effect_counter: dict[str, int],
    providers: list[_ScriptedProvider],
) -> None:
    await _seed(db)
    source_run, source_events = await _completed_run(db, providers)
    tool_result = next(
        event for event in source_events if event.event_type == EVENT_TOOL_RESULT
    )

    before = [(event.event_id, event.event_type) for event in source_events]

    stream = await _drain(replay_run(db, source_run.id, tool_result.event_id))

    assert stream[0]["type"] == "branch"
    assert stream[0]["origin"] == "replay"
    assert stream[0]["parent_run_id"] == source_run.id
    assert stream[0]["checkpoint_event_id"] == tool_result.event_id

    completed = stream[-1]
    assert completed["type"] == "complete"
    new_run = completed["run"]
    assert new_run["origin"] == "replay"
    assert new_run["parent_run_id"] == source_run.id
    assert new_run["forked_from_event_id"] == tool_result.event_id
    assert new_run["session_id"] == SESSION_ID
    assert new_run["sequence_id"] == 2
    assert new_run["status"] == "completed"

    # The decisive assertion: the tool ran once for the source run and was not
    # run again by the replay, even though the model asked for it again.
    assert side_effect_counter["runs"] == 1

    replay_events = await list_run_events(db, new_run["id"])
    assert replay_events[0].event_type == EVENT_RESUME
    assert replay_events[0].metadata["origin"] == "replay"
    replayed = next(
        event for event in replay_events if event.event_type == EVENT_TOOL_RESULT
    )
    assert replayed.metadata["replayed"] is True
    assert replayed.output["content"] == "wrote:alpha"
    assert replay_events[-1].event_type == "RUN_COMPLETED"

    # The source run is byte-for-byte unchanged.
    after = [(event.event_id, event.event_type) for event in await list_run_events(db, source_run.id)]
    assert after == before
    source = await db.get(ResearchRun, source_run.id)
    assert source is not None
    assert source.status == "completed"
    assert source.answer_text == source_run.answer_text

    children = await list_child_runs(db, source_run.id)
    assert [child.id for child in children] == [new_run["id"]]


async def test_replay_uses_nearest_earlier_checkpoint(
    db: AsyncSession,
    tool_registry: ToolRegistry,
    side_effect_counter: dict[str, int],
    providers: list[_ScriptedProvider],
) -> None:
    await _seed(db)
    source_run, source_events = await _completed_run(db, providers)

    tool_result = next(
        event for event in source_events if event.event_type == EVENT_TOOL_RESULT
    )
    second_llm_request = [
        event for event in source_events if event.event_type == EVENT_LLM_REQUEST
    ][1]
    # That request has no checkpoint of its own; the one before it must be used.
    assert second_llm_request.has_checkpoint is False

    stream = await _drain(replay_run(db, source_run.id, second_llm_request.event_id))

    assert stream[0]["checkpoint_event_id"] == tool_result.event_id
    assert stream[-1]["type"] == "complete"
    assert side_effect_counter["runs"] == 1


# ---------------------------------------------------------------------------
# Fork
# ---------------------------------------------------------------------------


async def test_fork_branches_into_its_own_session(
    db: AsyncSession,
    tool_registry: ToolRegistry,
    side_effect_counter: dict[str, int],
    providers: list[_ScriptedProvider],
) -> None:
    await _seed(db)
    source_run, source_events = await _completed_run(db, providers)
    tool_result = next(
        event for event in source_events if event.event_type == EVENT_TOOL_RESULT
    )
    instruction = "换一个更保守的策略重新论证"

    stream = await _drain(fork_run(db, source_run.id, tool_result.event_id, instruction))

    assert stream[0]["type"] == "branch"
    assert stream[0]["origin"] == "fork"
    assert stream[0]["instruction"] == instruction

    new_run = stream[-1]["run"]
    assert new_run["origin"] == "fork"
    assert new_run["parent_run_id"] == source_run.id
    assert new_run["forked_from_event_id"] == tool_result.event_id
    assert new_run["fork_instruction"] == instruction
    assert new_run["query"] == instruction
    assert new_run["session_id"] != SESSION_ID

    branch = await db.get(ChatSession, new_run["session_id"])
    assert branch is not None
    assert branch.title.startswith("分支 · ")

    # The restored transcript ends with the new instruction, so the model
    # continues from the checkpoint but heads in a new direction.
    fork_events = await list_run_events(db, new_run["id"])
    first_llm_request = next(
        event for event in fork_events if event.event_type == EVENT_LLM_REQUEST
    )
    assert first_llm_request.input["messages"][-1] == {
        "role": "user",
        "content": instruction,
    }

    # Forking replays the family's side effects too, and never writes into the
    # source session.
    assert side_effect_counter["runs"] == 1
    source_session = await db.get(ChatSession, SESSION_ID)
    assert source_session is not None
    assert source_session.last_sequence_id == 1


# ---------------------------------------------------------------------------
# Refusals leave the source run alone
# ---------------------------------------------------------------------------


async def test_time_travel_refusals(
    db: AsyncSession,
    tool_registry: ToolRegistry,
) -> None:
    project, _ = await _seed(db)

    with pytest.raises(TimeTravelError, match="Run not found"):
        await _drain(replay_run(db, "run-missing", "evt-missing"))

    with pytest.raises(TimeTravelError, match="Fork instruction is required"):
        await _drain(fork_run(db, "run-missing", "evt-missing", "   "))

    busy_session = ChatSession(id="sess-busy", project_id=project.id)
    db.add(busy_session)
    await db.commit()
    busy_run = await create_pending_run(
        db,
        project=project,
        session=busy_session,
        request=_request("sess-busy", "仍在执行的轮次"),
        trace_id="trace-busy",
    )
    assert busy_run.status == "running"
    with pytest.raises(TimeTravelError, match="still executing"):
        await _drain(replay_run(db, busy_run.id, "evt-any"))

    # A run whose events carry no checkpoint cannot be resumed from them.
    bare_session = ChatSession(id="sess-bare", project_id=project.id)
    db.add(bare_session)
    await db.commit()
    bare_request = _request("sess-bare", "没有 checkpoint 的轮次")
    bare_run = await create_pending_run(
        db,
        project=project,
        session=bare_session,
        request=bare_request,
        trace_id="trace-bare",
        status="completed",
    )
    recorder = AgentTraceRecorder(db, bare_run, bare_request)
    await recorder.start()
    bare_event = await recorder.record(
        TraceEventDraft(event_type=EVENT_LLM_REQUEST, name="LLM request")
    )
    assert bare_event is not None

    with pytest.raises(TimeTravelError, match="No checkpoint recorded at or before"):
        await _drain(replay_run(db, bare_run.id, bare_event.event_id))

    with pytest.raises(ValueError, match="Event not found in run"):
        await get_run_event(db, bare_run.id, "evt-missing")


# ---------------------------------------------------------------------------
# Payload hygiene / idempotency key stability
# ---------------------------------------------------------------------------


def test_trace_payloads_are_redacted() -> None:
    payload = redact(
        {
            "api_key": "sk-live-123",
            "Authorization": "Bearer abc.def.ghi",
            "note": "password=hunter2",
            "dsn": "mysql://agent:secret@db.internal:3306/app",
            "tool_call_id": "call-1",
        }
    )

    assert payload["api_key"] == "***"
    assert payload["Authorization"] == "***"
    assert "hunter2" not in payload["note"]
    assert "secret@" not in payload["dsn"]
    assert payload["tool_call_id"] == "call-1"


def test_idempotency_key_is_stable_for_reordered_arguments() -> None:
    first = make_idempotency_key("run-1", "counter_write", {"label": "alpha", "n": 1})
    reordered = make_idempotency_key("run-1", "counter_write", {"n": 1, "label": "alpha"})
    other_scope = make_idempotency_key("run-2", "counter_write", {"label": "alpha", "n": 1})

    assert first == reordered
    assert first != other_scope
    assert len(first) == 32

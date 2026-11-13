"""The single execution entry for one agent turn.

run_agent is the one real Agent lifecycle:

prepare turn
-> yield plan
-> execute LLM/tool loop
-> yield trace events
-> yield answer
-> write Working Memory
-> attach answer quality
-> persist ResearchRun
-> start long-term memory maintenance
-> yield complete

ContextBuilder is responsible only for building the messages sent to the model.

_execute_tool_loop is responsible only for the LLM <-> tool loop.
It does not query Project/Session, write memory, persist ResearchRun,
or start background work.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.actions.services import (
    append_agent_evidence,
    create_pending_run,
    get_chat_session,
    get_project_todo,
    mark_run_failed,
    persist_research_run,
    run_to_detail,
)
from backend.research_agent.agent.context import ContextBuilder
from backend.research_agent.agent.planner import agent_plan
from backend.research_agent.assets.operations import resolve_assets
from backend.research_agent.config import settings
from backend.research_agent.context.db_models import (
    ChatSession,
    Project,
    ResearchRun,
    Todo,
)
from backend.research_agent.context.models import (
    AnswerResponse,
    BuildContextResponse,
    ConsolidateMemoryRequest,
    EvidenceItem,
    PlanExecutionStep,
    PlanTasksResponse,
    RetrieveResponse,
    TurnScopedRequest,
)
from backend.research_agent.memory.manager import record_turn_memory
from backend.research_agent.memory.short_term import strip_internal_keys
from backend.research_agent.memory.short_term_store import ShortTermRuntime
from backend.research_agent.projects.operations import get_project
from backend.research_agent.rag.answering import (
    agent_should_use_direct_llm_fallback,
    attach_answer_quality,
    citations_from_evidence,
    synthesize_agent_answer,
    try_direct_llm_answer,
)
from backend.research_agent.rag.pipeline import mark_tasks_completed
from backend.research_agent.runtime.bootstrap import get_tool_registry
from backend.research_agent.runtime.contracts import (
    ToolContext,
    ToolResult,
)
from backend.research_agent.runtime.errors import ToolError
from backend.research_agent.runtime.memory_tasks import (
    start_long_term_memory_maintenance,
)
from backend.research_agent.runtime.providers import (
    ChatProvider,
    OpenAICompatibleProvider,
)
from backend.research_agent.runs.trace import (
    EVENT_AGENT_DECISION,
    EVENT_ERROR,
    EVENT_FINAL_ANSWER,
    EVENT_LLM_REQUEST,
    EVENT_LLM_RESPONSE,
    EVENT_MEMORY_WRITE,
    EVENT_RESUME,
    EVENT_RUN_COMPLETED,
    EVENT_STATE_UPDATE,
    EVENT_TOOL_CALL,
    EVENT_TOOL_RESULT,
    EVENT_USER_MESSAGE,
    AgentResumeState,
    AgentTraceRecorder,
    TraceEventDraft,
    build_checkpoint_snapshot,
    make_idempotency_key,
    resume_state_from_snapshot,
)


logger = logging.getLogger("uvicorn.error")

_TOOL_OUTPUT_LIMIT = 4000
_HISTORY_CONTENT_LIMIT = 1200


def _preview(text: str, limit: int) -> str:
    """Return a short one-line preview."""

    return " ".join(text.split())[:limit].strip()


def _serialize_success(result: ToolResult) -> str:
    return json.dumps(
        {
            "ok": True,
            "summary": result.summary,
            "output": result.content[:_TOOL_OUTPUT_LIMIT],
        },
        ensure_ascii=False,
        default=str,
    )


def _serialize_error(error: ToolError) -> str:
    return json.dumps(
        {
            "ok": False,
            "error": error.to_payload(),
        },
        ensure_ascii=False,
        default=str,
    )


# ---------------------------------------------------------------------------
# Turn preparation
# ---------------------------------------------------------------------------


@dataclass
class PreparedTurn:
    """Data prepared before the agent starts thinking."""

    project: Project
    session: ChatSession
    todo: Todo | None
    messages: list[dict[str, str]]
    context: BuildContextResponse
    short_term: ShortTermRuntime | None = None


def _ensure_next_sequence(
    session: ChatSession,
    sequence_id: int,
) -> None:
    expected = session.last_sequence_id + 1

    if sequence_id != expected:
        raise ValueError(
            f"Sequence id must be {expected} for this session"
        )


async def _prepare_turn(
    db: AsyncSession,
    request: TurnScopedRequest,
) -> PreparedTurn:
    """Load persisted state and build model messages."""

    project = await get_project(
        db,
        request.project_id,
    )

    session = await get_chat_session(
        db,
        request.project_id,
        request.session_id,
    )

    todo = (
        await get_project_todo(
            db,
            project.id,
            request.todo_id,
        )
        if request.todo_id
        else None
    )

    _ensure_next_sequence(
        session,
        request.sequence_id,
    )

    assets = await resolve_assets(db)

    # 短期记忆：加载本会话的原始消息；本轮用户消息也进入同一转录。
    short_term = ShortTermRuntime(db, project.id, session.id)
    history = await short_term.load_history()
    history.append(
        await short_term.append("user", request.user_query)
    )

    #构建message
    messages = await ContextBuilder(
        db,
        request,
        project=project,
        session=session,
        assets=assets,
        todo=todo,
        history=history,
    ).build_messages()

    # 调用模型前检查令牌占用：达到触发线就先压缩，再重组上下文。
    messages = await short_term.compact(messages, user_query=request.user_query)
    messages = await short_term.compose(messages)

    #Persist the messages built for this turn so the run detail can replay them.
    context = BuildContextResponse(
        project_id=project.id,
        session_id=session.id,
        sequence_id=request.sequence_id,
        instruction_context=messages[0]["content"] if messages else "",
        session_context=short_term.block_text(messages),
        evidence_context="",
        task_state_context="",
        memory_context="",
        packed_context="\n\n".join(str(message["content"]) for message in messages),
    )

    return PreparedTurn(
        project=project,
        session=session,
        todo=todo,
        messages=messages,
        context=context,
        short_term=short_term,
    )


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------


async def run_agent(
    db: AsyncSession,
    request: TurnScopedRequest,
) -> AsyncIterator[dict[str, object]]:
    """Execute one user turn and stream its events.

    The run record is created *before* the loop starts so its events and
    checkpoints have an owner, and so a turn that dies mid-flight is visible as
    ``status="running"`` instead of simply missing.
    """

    prepared = await _prepare_turn(
        db,
        request,
    )

    trace_id = f"trace-{uuid.uuid4().hex[:12]}"

    run = await create_pending_run(
        db,
        project=prepared.project,
        session=prepared.session,
        request=request,
        trace_id=trace_id,
        context=prepared.context,
        plan=agent_plan(request),
    )

    yield {
        "type": "plan",
        "plan": agent_plan(request).model_dump(mode="json"),
    }

    # Trace events are pushed onto this queue as the loop records them, so the
    # client sees the timeline grow instead of waiting for the whole turn.
    queue: asyncio.Queue[dict[str, object] | None] = asyncio.Queue()

    def emit_agent_event(payload: dict[str, object]) -> None:
        queue.put_nowait({"type": "agent_event", "event": payload})

    recorder = AgentTraceRecorder(
        db,
        run,
        request,
        emit=emit_agent_event,
    )

    await recorder.start()

    await recorder.record(
        TraceEventDraft(
            event_type=EVENT_USER_MESSAGE,
            name="User message",
            input={
                "user_query": request.user_query,
                "asset_ids": list(request.asset_ids),
                "todo_id": request.todo_id,
            },
            output={"messages": prepared.messages},
            metadata={
                "project_id": request.project_id,
                "session_id": request.session_id,
                "sequence_id": request.sequence_id,
            },
        ),
        checkpoint=build_checkpoint_snapshot(
            request=request,
            messages=prepared.messages,
            history=[],
            evidence_items=[],
            trace=[],
            step_number=0,
            plan=agent_plan(request),
            context=prepared.context,
        ),
    )

    async for event in _stream_loop_then_finish(
        db,
        prepared=prepared,
        request=request,
        run=run,
        recorder=recorder,
        queue=queue,
        trace_id=trace_id,
        messages=prepared.messages,
        context=prepared.context,
    ):
        yield event


async def _stream_loop_then_finish(
    db: AsyncSession,
    *,
    prepared: PreparedTurn,
    request: TurnScopedRequest,
    run: ResearchRun,
    recorder: AgentTraceRecorder,
    queue: "asyncio.Queue[dict[str, object] | None]",
    trace_id: str,
    messages: list[dict[str, Any]],
    resume: AgentResumeState | None = None,
    replay_cache: dict[str, dict[str, Any]] | None = None,
    idempotency_scope: str | None = None,
    context: BuildContextResponse | None = None,
) -> AsyncIterator[dict[str, object]]:
    """Run the loop while streaming its events, then finish the turn.

    Shared by a normal turn and by replay/fork, which differ only in the state
    they start from.
    """

    trace_steps: list[PlanExecutionStep] = []
    produced: dict[str, Any] = {}

    async def drive() -> None:
        try:
            produced["result"] = await _execute_tool_loop(
                db,
                request,
                messages=messages,
                on_step=trace_steps.append,
                recorder=recorder,
                resume=resume,
                replay_cache=replay_cache,
                idempotency_scope=idempotency_scope,
                context=context,
                short_term=prepared.short_term,
            )
        finally:
            queue.put_nowait(None)

    loop_task = asyncio.create_task(drive())

    try:
        while True:
            queued = await queue.get()
            if queued is None:
                break
            yield queued

        #实际的loop循环
        await loop_task
    except Exception as exc:
        # A failed turn must not leave the run looking completed or the events
        # dangling; record the failure on this run only.
        await recorder.record(
            TraceEventDraft(
                event_type=EVENT_ERROR,
                name="Agent turn failed",
                output={"error": str(exc), "error_type": type(exc).__name__},
                metadata={"stage": "run_agent"},
            )
        )
        await mark_run_failed(db, run, detail=str(exc))
        raise
    finally:
        # Client went away before the loop finished: stop it instead of leaving
        # an orphan task writing to a closed session.
        if not loop_task.done():
            loop_task.cancel()
            await asyncio.gather(loop_task, return_exceptions=True)

    if "result" not in produced:
        raise RuntimeError("Agent loop produced no result")

    plan, retrieval, answer = produced["result"]

    # Final answer joins the session transcript so the next turn sees this turn
    # in its rolling history (the user message was written when the turn began).
    await _persist_message(
        prepared.short_term,
        {"role": "assistant", "content": answer.answer},
    )

    for step in trace_steps:
        yield {
            "type": "trace",
            "step": step.model_dump(mode="json"),
        }

    yield {
        "type": "solver_summary",
        "solver_summary": plan.solver_summary,
        "replan_count": plan.replan_count,
        "replan_reason": plan.replan_reason,
    }

    # The provider currently returns the whole answer in one response.
    yield {
        "type": "answer_delta",
        "delta": answer.answer,
        "answer": answer.answer,
    }

    # 写入workingmemory
    memory = await record_turn_memory(
        db,
        ConsolidateMemoryRequest(
            project_id=request.project_id,
            session_id=request.session_id,
            sequence_id=request.sequence_id,
            user_query=request.user_query,
            asset_ids=request.asset_ids,
            todo_id=request.todo_id,
            answer=answer.answer,
            citations=answer.citations,
        ),
        todo=prepared.todo,
    )

    await recorder.record(
        TraceEventDraft(
            event_type=EVENT_MEMORY_WRITE,
            name="Working memory written",
            output={
                "memory_updates": [
                    item.model_dump() for item in memory.memory_updates
                ],
            },
            metadata={"stage": "working_memory"},
        )
    )

    answer = attach_answer_quality(
        plan,
        retrieval,
        answer,
        memory,
    )

    yield {
        "type": "answer_quality",
        "quality": answer.quality.model_dump(mode="json"),
    }

    #每轮任务的持久化存储
    run = await persist_research_run(
        db,
        project=prepared.project,
        session=prepared.session,
        request=request,
        context=prepared.context,
        plan=plan,
        retrieval=retrieval,
        answer=answer,
        memory=memory,
        todo=prepared.todo,
        trace_id=trace_id,
        run=run,
    )

    await recorder.record(
        TraceEventDraft(
            event_type=EVENT_RUN_COMPLETED,
            name="Run completed",
            output={
                "status": run.status,
                "answer_length": len(run.answer_text or ""),
            },
            metadata={"stage": "persist"},
        )
    )

    #长期记忆汇总
    start_long_term_memory_maintenance(
        prepared.project.id,
        prepared.session.id,
        request.sequence_id,
    )

    yield {
        "type": "complete",
        "run": run_to_detail(run).model_dump(mode="json"),
    }


async def _compact_before_model_call(
    messages: list[dict[str, Any]],
    *,
    short_term: ShortTermRuntime | None,
    user_query: str,
) -> list[dict[str, Any]]:
    """Compaction check before each model call.

    When the context is at the trigger line the older messages are folded into
    the rolling summary / pinned state (and dropped), then the block is rebuilt
    ahead of the recent raw messages. This is also the post-tool-result check:
    the next iteration of the loop calls it again with the tool output included.
    """

    if short_term is None:
        return messages
    compacted = await short_term.compact(messages, user_query=user_query)
    return await short_term.compose(compacted)


async def _persist_message(
    short_term: ShortTermRuntime | None,
    message: dict[str, Any],
) -> dict[str, Any]:
    """Write one assistant/tool message to the session transcript."""

    if short_term is None:
        return message
    role = str(message.get("role") or "")
    if role not in {"assistant", "tool"}:
        return message
    stored = await short_term.append(
        role,
        "" if message.get("content") is None else str(message.get("content")),
        tool_call_id=message.get("tool_call_id"),
        tool_calls=message.get("tool_calls"),
    )
    seq = stored.get("_st_seq")
    if seq is not None:
        message["_st_seq"] = seq
    return message


# ---------------------------------------------------------------------------
# LLM / tool loop
# ---------------------------------------------------------------------------


async def _execute_tool_loop(
    db: AsyncSession,
    request: TurnScopedRequest,
    *,
    messages: list[dict[str, Any]],
    on_step: Callable[[PlanExecutionStep], None] | None = None,
    provider: ChatProvider | None = None,
    recorder: AgentTraceRecorder | None = None,
    resume: AgentResumeState | None = None,
    replay_cache: dict[str, dict[str, Any]] | None = None,
    idempotency_scope: str | None = None,
    context: BuildContextResponse | None = None,
    short_term: ShortTermRuntime | None = None,
) -> tuple[
    PlanTasksResponse,
    RetrieveResponse,
    AnswerResponse,
]:
    """Run the native tool-calling loop.

    ``recorder`` persists the execution trace; ``resume`` starts the loop from a
    checkpoint (replay/fork) instead of from freshly built messages, and
    ``replay_cache`` supplies already-recorded results for side-effecting tools
    so replaying never repeats their side effects.
    """

    registry = get_tool_registry()
    tools = registry.list_tools()

    chat = provider or OpenAICompatibleProvider(
        api_base=settings.llm_api_base,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout=60.0,
        temperature=0.1,
        max_tokens=1200,
    )

    provider_tools = chat.to_tools(tools)

    tool_context = ToolContext(
        db=db,
        request=request,
    )

    base_plan = (
        resume.plan
        if resume is not None and resume.plan is not None
        else agent_plan(request)
    )

    plan = base_plan.model_copy(
        update={
            "planner_mode": "agent_native_tool_loop",
            "plan_summary": (
                "Agent 使用原生 tool calling 循环，"
                f"当前可用工具：{', '.join(tool.name for tool in tools)}。"
            ),
        }
    )

    tools_by_name = {tool.name: tool for tool in tools}

    if resume is not None:
        # Restored from a checkpoint: the transcript, evidence and step cursor
        # come back exactly as they were, so earlier work is not repeated.
        messages = [dict(message) for message in resume.messages] or list(messages)
        trace: list[PlanExecutionStep] = list(resume.trace)
        history: list[dict[str, object]] = list(resume.history)
        evidence_items: list[EvidenceItem] = list(resume.evidence_items)
        final_text = resume.final_text
        start_step = max(resume.step_number, 0) + 1
        checkpoint_context = resume.context or context
    else:
        messages = list(messages)
        trace = []
        history = []
        evidence_items = []
        final_text = ""
        start_step = 1
        checkpoint_context = context

    cache = dict(replay_cache or {})
    idempotency_scope = (
        idempotency_scope
        or (recorder.run.id if recorder is not None else request.session_id)
    )

    def snapshot(plan_value: PlanTasksResponse | None = None) -> dict[str, Any]:
        return build_checkpoint_snapshot(
            request=request,
            messages=messages,
            history=history,
            evidence_items=evidence_items,
            trace=trace,
            step_number=step_number,
            plan=plan if plan_value is None else plan_value,
            final_text=final_text,
            context=checkpoint_context,
        )

    step_number = start_step

    def append_step(step: PlanExecutionStep) -> None:
        trace.append(step)

        if on_step is not None:
            on_step(step)

    for step_number in range(
        start_step,
        max(settings.agent_max_steps, 1) + 1,
    ):
        # 每次调用模型前检查上下文容量；超线就先压缩再重组。
        messages = await _compact_before_model_call(
            messages,
            short_term=short_term,
            user_query=request.user_query,
        )
        model_messages = strip_internal_keys(messages)

        if recorder is not None:
            await recorder.record(
                TraceEventDraft(
                    event_type=EVENT_LLM_REQUEST,
                    name=f"LLM request · step {step_number}",
                    input={
                        "model": getattr(chat, "model", "") or settings.llm_model,
                        "messages": list(model_messages),
                        "tools": sorted(tools_by_name),
                    },
                    metadata={
                        "step": step_number,
                        "message_count": len(model_messages),
                        "resumed": resume is not None,
                    },
                )
            )

        llm_started_at = time.perf_counter()

        try:
            turn = await chat.complete(
                model_messages,
                provider_tools,
            )

        except (
            httpx.HTTPError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            logger.warning(
                "native_tool_call_failed step=%s error=%s",
                step_number,
                exc,
            )
            if recorder is not None:
                await recorder.record(
                    TraceEventDraft(
                        event_type=EVENT_ERROR,
                        name=f"LLM call failed · step {step_number}",
                        input={"step": step_number},
                        output={
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                        },
                        metadata={"step": step_number, "stage": "llm", "recoverable": True},
                        latency_ms=(time.perf_counter() - llm_started_at) * 1000,
                    )
                )
            break

        llm_latency_ms = (time.perf_counter() - llm_started_at) * 1000

        if recorder is not None:
            await recorder.record(
                TraceEventDraft(
                    event_type=EVENT_LLM_RESPONSE,
                    name=f"LLM response · step {step_number}",
                    input={"step": step_number},
                    output={
                        "content": turn.content,
                        "finish_reason": turn.finish_reason,
                        "tool_calls": [
                            {
                                "id": call.id,
                                "name": call.name,
                                "arguments": call.arguments,
                                "parse_error": call.parse_error,
                            }
                            for call in turn.tool_calls
                        ],
                    },
                    metadata={
                        "step": step_number,
                        "tool_call_count": len(turn.tool_calls),
                    },
                    latency_ms=llm_latency_ms,
                    token_usage=dict(turn.usage or {}),
                )
            )

        # No tool call means the model has produced its final answer.
        if not turn.tool_calls:
            final_text = turn.content.strip()

            if recorder is not None:
                await recorder.record(
                    TraceEventDraft(
                        event_type=EVENT_AGENT_DECISION,
                        name="Agent decided to answer",
                        output={
                            "decision": "final_answer",
                            "thought": turn.content,
                        },
                        metadata={"step": step_number},
                    )
                )

            append_step(
                PlanExecutionStep(
                    step_id=f"agent-step-{step_number}-final",
                    task_id="task-3",
                    title="Agent final answer",
                    action="agent_final",
                    summary=(
                        _preview(final_text, 260)
                        or "Agent 决定结束并生成最终回答。"
                    ),
                    evidence_labels=[
                        item.label
                        for item in evidence_items
                    ],
                )
            )

            break

        if recorder is not None:
            await recorder.record(
                TraceEventDraft(
                    event_type=EVENT_AGENT_DECISION,
                    name="Agent decided to call tools",
                    output={
                        "decision": "tool_calls",
                        "thought": turn.content,
                        "tools": [call.name for call in turn.tool_calls],
                    },
                    metadata={"step": step_number},
                )
            )

        # Keep the assistant tool-call message in the model transcript.
        messages.append(
            await _persist_message(short_term, chat.assistant_message(turn))
        )

        for call_index, call in enumerate(
            turn.tool_calls,
            start=1,
        ):
            step_suffix = (
                f"{step_number}-{call_index}"
            )

            action_summary = (
                f"thought={turn.content or '未提供'}; "
                f"action={call.name}; "
                f"args={json.dumps(call.arguments, ensure_ascii=False, default=str)}"
            )

            append_step(
                PlanExecutionStep(
                    step_id=(
                        f"agent-step-{step_suffix}-action"
                    ),
                    task_id="task-1",
                    title=f"Agent action: {call.name}",
                    action="agent_action",
                    summary=action_summary,
                )
            )

            history.append(
                {
                    "kind": "action",
                    "step": step_number,
                    "thought": turn.content,
                    "action": call.name,
                    "arguments": call.arguments,
                }
            )

            # Idempotency: the same tool + arguments inside the same run family
            # always produces the same key, so a replay can recognise a
            # side-effecting call it has already performed.
            idempotency_key = make_idempotency_key(
                idempotency_scope,
                call.name,
                call.arguments,
            )
            tool_definition = tools_by_name.get(call.name)
            read_only = bool(getattr(tool_definition, "read_only", True))
            replay_entry = cache.get(idempotency_key) if not read_only else None

            call_event = None

            if recorder is not None:
                call_event = await recorder.record(
                    TraceEventDraft(
                        event_type=EVENT_TOOL_CALL,
                        name=f"Tool call: {call.name}",
                        input={
                            "tool_name": call.name,
                            "arguments": call.arguments,
                            "raw_arguments": call.raw_arguments,
                        },
                        metadata={
                            "step": step_number,
                            "call_index": call_index,
                            "tool_call_id": call.id,
                            "idempotency_key": idempotency_key,
                            "read_only": read_only,
                        },
                    )
                )

            tool_started_at = time.perf_counter()
            replayed = replay_entry is not None
            # Evidence contributed by this call alone, so a checkpoint can later
            # hand the recorded result back verbatim.
            added_evidence: list[EvidenceItem] = []

            if call.parse_error:
                observation_summary = "工具参数解析失败"
                observation_content = call.parse_error
                observation_status = "failed"

                metadata: dict[str, object] = {
                    "error": call.parse_error,
                }

                tool_message_content = json.dumps(
                    {
                        "ok": False,
                        "error": {
                            "code": "invalid_arguments",
                            "message": call.parse_error,
                            "details": {
                                "tool_name": call.name,
                                "raw_arguments": call.raw_arguments,
                            },
                        },
                    },
                    ensure_ascii=False,
                    default=str,
                )

            elif replayed:
                # A previous execution of this exact side-effecting call is on
                # record: reuse its result instead of performing it twice.
                observation_summary = str(replay_entry.get("summary") or "")
                observation_content = str(replay_entry.get("content") or "")
                observation_status = str(replay_entry.get("status") or "completed")

                metadata = dict(replay_entry.get("metadata") or {})

                tool_message_content = str(replay_entry.get("tool_message") or "")

                added_evidence = [
                    EvidenceItem.model_validate(item)
                    for item in replay_entry.get("evidence_items") or []
                ]
                evidence_items.extend(added_evidence)

            else:
                try:
                    result = await registry.execute(
                        call.name,
                        tool_context,
                        call.arguments,
                    )

                except ToolError as exc:
                    observation_summary = (
                        f"工具调用失败：{exc.message}"
                    )
                    observation_content = exc.message
                    observation_status = "failed"

                    metadata = {
                        "error": exc.code,
                        "details": exc.details,
                    }

                    tool_message_content = (
                        _serialize_error(exc)
                    )

                else:
                    merged_evidence = append_agent_evidence(
                        evidence_items,
                        result.evidence_items,
                    )
                    added_evidence = merged_evidence[len(evidence_items):]
                    evidence_items = merged_evidence

                    observation_summary = result.summary
                    observation_content = result.content
                    observation_status = "completed"

                    metadata = dict(result.metadata)

                    tool_message_content = (
                        _serialize_success(result)
                    )

            tool_latency_ms = (time.perf_counter() - tool_started_at) * 1000

            # Feed the tool result back to the model.
            messages.append(
                await _persist_message(
                    short_term,
                    chat.tool_message(
                        call.id,
                        tool_message_content,
                    ),
                )
            )

            history.append(
                {
                    "kind": "observation",
                    "step": step_number,
                    "tool": call.name,
                    "summary": observation_summary,
                    "content": observation_content[
                        :_HISTORY_CONTENT_LIMIT
                    ],
                    "metadata": metadata,
                    "evidence_labels": [
                        item.label
                        for item in evidence_items
                    ],
                }
            )

            append_step(
                PlanExecutionStep(
                    step_id=(
                        f"agent-step-{step_suffix}-observation"
                    ),
                    task_id="task-2",
                    title=f"Observation: {call.name}",
                    action="agent_observation",
                    summary=(
                        f"{observation_summary} "
                        f"{_preview(observation_content, 220)}"
                    ),
                    status=observation_status,
                    evidence_labels=[
                        item.label
                        for item in evidence_items
                    ],
                )
            )

            if recorder is not None:
                if observation_status == "failed":
                    await recorder.record(
                        TraceEventDraft(
                            event_type=EVENT_ERROR,
                            name=f"Tool failed: {call.name}",
                            output={
                                "summary": observation_summary,
                                "content": observation_content,
                                "metadata": metadata,
                            },
                            metadata={
                                "step": step_number,
                                "tool_call_id": call.id,
                                "stage": "tool",
                            },
                            parent_event_id=(
                                call_event.event_id if call_event is not None else None
                            ),
                        )
                    )

                # Checkpoint the state right after this observation: a replay
                # from here resumes at the next model turn without re-running
                # anything above it.
                await recorder.record(
                    TraceEventDraft(
                        event_type=EVENT_TOOL_RESULT,
                        name=f"Tool result: {call.name}",
                        input={
                            "tool_call_id": call.id,
                            "arguments": call.arguments,
                        },
                        output={
                            "ok": observation_status == "completed",
                            "status": observation_status,
                            "summary": observation_summary,
                            "content": observation_content,
                            "metadata": metadata,
                            "tool_name": call.name,
                            "tool_call_id": call.id,
                            "tool_message": tool_message_content,
                            "evidence_items": [
                                item.model_dump() for item in added_evidence
                            ],
                        },
                        metadata={
                            "step": step_number,
                            "tool_call_id": call.id,
                            "idempotency_key": idempotency_key,
                            "read_only": read_only,
                            "replayed": replayed,
                        },
                        latency_ms=tool_latency_ms,
                        parent_event_id=(
                            call_event.event_id if call_event is not None else None
                        ),
                    ),
                    checkpoint=snapshot(),
                )

    # If the native loop ended without a usable final answer,
    # synthesize one from the collected history/evidence.
    if not final_text.strip():
        final_text, synthesized = await asyncio.to_thread(
            synthesize_agent_answer,
            request,
            mode="agent_native_tool",
            final_text="",
            history=history,
            evidence_items=evidence_items,
        )

        append_step(
            PlanExecutionStep(
                step_id="agent-final-synthesis",
                task_id="task-3",
                title=(
                    "Agent final synthesis"
                    if synthesized
                    else "Agent final fallback"
                ),
                action="agent_final",
                summary=_preview(
                    final_text,
                    260,
                ),
                evidence_labels=[
                    item.label
                    for item in evidence_items
                ],
            )
        )

    retrieval = RetrieveResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        retrieval_mode="agent_native_tool_loop",
        evidence_items=evidence_items,
    )

    answer_text = final_text.strip()
    direct_fallback_used = False

    if agent_should_use_direct_llm_fallback(
        answer_text,
        history,
        evidence_items,
    ):
        fallback = await asyncio.to_thread(
            try_direct_llm_answer,
            request,
            reason=(
                "agent native tools did not produce "
                "usable evidence or answer"
            ),
            observations=history,
        )

        if fallback:
            answer_text = fallback
            direct_fallback_used = True

            append_step(
                PlanExecutionStep(
                    step_id="agent-direct-llm-fallback",
                    task_id="task-3",
                    title="Agent direct LLM fallback",
                    action="agent_final",
                    summary=_preview(
                        answer_text,
                        260,
                    ),
                    evidence_labels=[],
                )
            )

    answer = AnswerResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        answer=answer_text,
        citations=(
            []
            if direct_fallback_used
            else citations_from_evidence(
                evidence_items
            )
        ),
    )

    action_count = len(
        [
            item
            for item in history
            if item.get("kind") == "action"
        ]
    )

    observation_count = len(
        [
            item
            for item in history
            if item.get("kind") == "observation"
        ]
    )

    plan = plan.model_copy(
        update={
            "tasks": mark_tasks_completed(
                plan.tasks
            ),
            "execution_trace": trace,
            "solver_summary": (
                f"Agent 完成 {action_count} 个决策步骤，"
                f"调用 {observation_count} 次工具，"
                f"保留 {len(evidence_items)} 条证据。"
            ),
            "replan_count": 0,
            "replan_reason": "",
        }
    )

    if recorder is not None:
        await recorder.record(
            TraceEventDraft(
                event_type=EVENT_FINAL_ANSWER,
                name="Final answer",
                output={
                    "answer": answer.answer,
                    "citations": [
                        citation.model_dump() for citation in answer.citations
                    ],
                    "direct_llm_fallback": direct_fallback_used,
                    "evidence_count": len(evidence_items),
                },
                metadata={
                    "step_number": step_number,
                    "action_count": action_count,
                    "observation_count": observation_count,
                },
            ),
            checkpoint=snapshot(plan_value=plan),
        )

    return (
        plan,
        retrieval,
        answer,
    )
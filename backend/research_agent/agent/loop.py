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
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.actions.services import (
    append_agent_evidence,
    get_chat_session,
    get_project_todo,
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

    #构建message
    messages = await ContextBuilder(
        db,
        request,
        project=project,
        session=session,
        assets=assets,
        todo=todo,
    ).build_messages()

    #Persist the messages built for this turn so the run detail can replay them.
    context = BuildContextResponse(
        project_id=project.id,
        session_id=session.id,
        sequence_id=request.sequence_id,
        instruction_context=messages[0]["content"] if messages else "",
        session_context="",
        evidence_context="",
        task_state_context="",
        memory_context="",
        packed_context="\n\n".join(message["content"] for message in messages),
    )

    return PreparedTurn(
        project=project,
        session=session,
        todo=todo,
        messages=messages,
        context=context,
    )


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------


async def run_agent(
    db: AsyncSession,
    request: TurnScopedRequest,
) -> AsyncIterator[dict[str, object]]:
    """Execute one user turn and stream its events."""

    prepared = await _prepare_turn(
        db,
        request,
    )

    yield {
        "type": "plan",
        "plan": agent_plan(request).model_dump(mode="json"),
    }

    trace_events: list[PlanExecutionStep] = []

    #实际的loop循环
    plan, retrieval, answer = await _execute_tool_loop(
        db,
        request,
        messages=prepared.messages,
        on_step=trace_events.append,
    )

    for step in trace_events:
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

    trace_id = f"trace-{uuid.uuid4().hex[:12]}"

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
) -> tuple[
    PlanTasksResponse,
    RetrieveResponse,
    AnswerResponse,
]:
    """Run the native tool-calling loop."""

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

    plan = agent_plan(request).model_copy(
        update={
            "planner_mode": "agent_native_tool_loop",
            "plan_summary": (
                "Agent 使用原生 tool calling 循环，"
                f"当前可用工具：{', '.join(tool.name for tool in tools)}。"
            ),
        }
    )

    messages = list(messages)

    trace: list[PlanExecutionStep] = []
    history: list[dict[str, object]] = []
    evidence_items: list[EvidenceItem] = []

    final_text = ""

    def append_step(step: PlanExecutionStep) -> None:
        trace.append(step)

        if on_step is not None:
            on_step(step)

    for step_number in range(
        1,
        max(settings.agent_max_steps, 1) + 1,
    ):
        try:
            turn = await chat.complete(
                messages,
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
            break

        # No tool call means the model has produced its final answer.
        if not turn.tool_calls:
            final_text = turn.content.strip()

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

        # Keep the assistant tool-call message in the model transcript.
        messages.append(
            chat.assistant_message(turn)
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
                    evidence_items = append_agent_evidence(
                        evidence_items,
                        result.evidence_items,
                    )

                    observation_summary = result.summary
                    observation_content = result.content
                    observation_status = "completed"

                    metadata = dict(result.metadata)

                    tool_message_content = (
                        _serialize_success(result)
                    )

            # Feed the tool result back to the model.
            messages.append(
                chat.tool_message(
                    call.id,
                    tool_message_content,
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

    return (
        plan,
        retrieval,
        answer,
    )
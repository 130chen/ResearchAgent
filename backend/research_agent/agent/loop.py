from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable

import httpx
from sqlalchemy.orm import Session

from backend.research_agent.agent.planner import agent_plan
from backend.research_agent.config import settings
from backend.research_agent.context.models import (
    AnswerResponse,
    BuildContextResponse,
    EvidenceItem,
    PlanExecutionStep,
    PlanTasksResponse,
    RetrieveResponse,
    TurnScopedRequest,
)
from backend.research_agent.runtime.bootstrap import get_tool_registry
from backend.research_agent.runtime.contracts import ToolContext, ToolResult
from backend.research_agent.runtime.errors import ToolError
from backend.research_agent.runtime.providers import ChatProvider, OpenAICompatibleProvider


logger = logging.getLogger("uvicorn.error")

_TOOL_OUTPUT_LIMIT = 4000
_HISTORY_CONTENT_LIMIT = 1200


def _system_prompt() -> str:
    return (
        "你是 Research Copilot 的多步研究 Agent。"
        "你可以调用提供的工具获取信息或执行操作。"
        "需要外部信息或需要产生副作用时，调用合适的工具；"
        "信息已经足够时，直接用自然语言回答，不要调用工具。"
        "只依据工具结果和给定上下文回答，不要编造工具结果。"
        "工具失败时，可以根据错误信息调整参数或换一种做法。"
    )


def _user_prompt(request: TurnScopedRequest, context: BuildContextResponse) -> str:
    return (
        f"用户问题：{request.user_query}\n\n"
        f"项目上下文：\n{context.packed_context[:3000]}"
    )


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
        {"ok": False, "error": error.to_payload()},
        ensure_ascii=False,
        default=str,
    )


async def execute_agent_plan(
    db: Session,
    request: TurnScopedRequest,
    context: BuildContextResponse,
    *,
    on_step: Callable[[PlanExecutionStep], None] | None = None,
    provider: ChatProvider | None = None,
) -> tuple[PlanTasksResponse, RetrieveResponse, AnswerResponse]:
    from backend.research_agent.actions import services as svc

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
    tool_context = ToolContext(db=db, request=request, build_context=context)

    plan = agent_plan(request).model_copy(
        update={
            "planner_mode": "agent_native_tool_loop",
            "plan_summary": (
                "Agent 使用原生 tool calling 循环，"
                f"当前可用工具：{', '.join(tool.name for tool in tools)}。"
            ),
        }
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _system_prompt()},
        {"role": "user", "content": _user_prompt(request, context)},
    ]
    trace: list[PlanExecutionStep] = []
    history: list[dict[str, object]] = []
    evidence_items: list[EvidenceItem] = []
    final_text = ""

    def append_step(step: PlanExecutionStep) -> None:
        trace.append(step)
        if on_step is not None:
            on_step(step)

    for step_number in range(1, max(settings.agent_max_steps, 1) + 1):
        try:
            turn = await chat.complete(messages, provider_tools)
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            logger.warning(
                "native_tool_call_failed step=%s error=%s",
                step_number,
                exc,
            )
            break

        if not turn.tool_calls:
            final_text = turn.content.strip()
            append_step(
                PlanExecutionStep(
                    step_id=f"agent-step-{step_number}-final",
                    task_id="task-3",
                    title="Agent final answer",
                    action="agent_final",
                    summary=(
                        svc.compact_text(final_text, 260)
                        or "Agent 决定结束并生成最终回答。"
                    ),
                    evidence_labels=[item.label for item in evidence_items],
                )
            )
            break

        messages.append(chat.assistant_message(turn))

        for call_index, call in enumerate(turn.tool_calls, start=1):
            step_suffix = f"{step_number}-{call_index}"
            action_summary = (
                f"thought={turn.content or '未提供'}; "
                f"action={call.name}; "
                f"args={json.dumps(call.arguments, ensure_ascii=False, default=str)}"
            )
            append_step(
                PlanExecutionStep(
                    step_id=f"agent-step-{step_suffix}-action",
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
                metadata: dict[str, object] = {"error": call.parse_error}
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
                    observation_summary = f"工具调用失败：{exc.message}"
                    observation_content = exc.message
                    observation_status = "failed"
                    metadata = {
                        "error": exc.code,
                        "details": exc.details,
                    }
                    tool_message_content = _serialize_error(exc)
                else:
                    evidence_items = svc.append_agent_evidence(
                        evidence_items,
                        result.evidence_items,
                    )
                    observation_summary = result.summary
                    observation_content = result.content
                    observation_status = "completed"
                    metadata = dict(result.metadata)
                    tool_message_content = _serialize_success(result)

            messages.append(
                chat.tool_message(call.id, tool_message_content)
            )
            history.append(
                {
                    "kind": "observation",
                    "step": step_number,
                    "tool": call.name,
                    "summary": observation_summary,
                    "content": observation_content[:_HISTORY_CONTENT_LIMIT],
                    "metadata": metadata,
                    "evidence_labels": [
                        item.label for item in evidence_items
                    ],
                }
            )
            append_step(
                PlanExecutionStep(
                    step_id=f"agent-step-{step_suffix}-observation",
                    task_id="task-2",
                    title=f"Observation: {call.name}",
                    action="agent_observation",
                    summary=(
                        f"{observation_summary} "
                        f"{svc.compact_text(observation_content, 220)}"
                    ),
                    status=observation_status,
                    evidence_labels=[item.label for item in evidence_items],
                )
            )

    if not final_text.strip():
        final_text, synthesized = await asyncio.to_thread(
            svc.synthesize_agent_answer,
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
                summary=svc.compact_text(final_text, 260),
                evidence_labels=[item.label for item in evidence_items],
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
    if svc.agent_should_use_direct_llm_fallback(
        answer_text,
        history,
        evidence_items,
    ):
        fallback = await asyncio.to_thread(
            svc.try_direct_llm_answer,
            request,
            reason="agent native tools did not produce usable evidence or answer",
            packed_context=context.packed_context,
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
                    summary=svc.compact_text(answer_text, 260),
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
            else svc.citations_from_evidence(evidence_items)
        ),
    )
    plan = plan.model_copy(
        update={
            "tasks": svc.mark_tasks_completed(plan.tasks),
            "execution_trace": trace,
            "solver_summary": (
                f"Agent 完成 {len([item for item in history if item.get('kind') == 'action'])} 个决策步骤，"
                f"调用 {len([item for item in history if item.get('kind') == 'observation'])} 次工具，"
                f"保留 {len(evidence_items)} 条证据。"
            ),
            "replan_count": 0,
            "replan_reason": "",
        }
    )
    return plan, retrieval, answer

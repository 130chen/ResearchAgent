from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Callable

import httpx
from sqlalchemy.orm import Session

from backend.research_agent.agent.planner import agent_plan, choose_agent_next_step
from backend.research_agent.agent.schemas import AgentToolObservation
from backend.research_agent.agent.tools import execute_agent_tool
from backend.research_agent.config import settings
from backend.research_agent.runtime.errors import ToolError
from backend.research_agent.context.models import (
    AnswerResponse,
    BuildContextResponse,
    EvidenceItem,
    PlanExecutionStep,
    PlanTasksResponse,
    RetrieveResponse,
    TurnScopedRequest,
)

async def execute_agent_plan(
    db: Session,
    request: TurnScopedRequest,
    context: BuildContextResponse,
    *,
    on_step: Callable[[PlanExecutionStep], None] | None = None,
) -> tuple[PlanTasksResponse, RetrieveResponse, AnswerResponse]:
    if (
        settings.agent_tool_protocol == "native"
        and settings.llm_provider in {"deepseek", "openai"}
        and settings.llm_api_key
    ):
        from backend.research_agent.agent.loop_native import (
            execute_agent_plan as execute_native_agent_plan,
        )

        return await execute_native_agent_plan(
            db,
            request,
            context,
            on_step=on_step,
        )
    from backend.research_agent.actions import services as svc

    plan = agent_plan(request)
    trace: list[PlanExecutionStep] = []
    history: list[dict[str, object]] = []
    evidence_items: list[EvidenceItem] = []
    final_text = ""

    def append_step(step: PlanExecutionStep) -> None:
        trace.append(step)
        if on_step is not None:
            on_step(step)
    #追踪3个变量 decision observation history
    #agent loop
    for step_number in range(1, max(settings.agent_max_steps, 1) + 1):
        #llm决定；choose_agent_next_step 内部用同步 httpx 调用 LLM，丢进线程池，不卡事件循环
        decision = await asyncio.to_thread(choose_agent_next_step, request, context, history)
        action_summary = (
            f"thought={decision.thought or '未提供'}; "
            f"action={decision.action}; args={json.dumps(decision.arguments, ensure_ascii=False, default=str)}"
        )
        append_step(
            PlanExecutionStep(
                step_id=f"agent-step-{step_number}-action",
                task_id="task-1",
                title=f"Agent action: {decision.action}",
                action="agent_action",
                summary=action_summary,
            )
        )
        history.append(
            {
                "kind": "action",
                "step": step_number,
                "thought": decision.thought,
                "action": decision.action,
                "arguments": decision.arguments,
            }
        )
        #最后一步，推出循环
        if decision.action == "final_answer":
            final_text = str(decision.arguments.get("answer") or "")
            append_step(
                PlanExecutionStep(
                    step_id=f"agent-step-{step_number}-final",
                    task_id="task-4",
                    title="Agent final answer",
                    action="agent_final",
                    summary=svc.compact_text(final_text, 260) or "Agent 决定结束并生成最终回答。",
                    evidence_labels=[item.label for item in evidence_items],
                )
            )
            break
        #执行工具
        try:
            observation = await execute_agent_tool(db, request, context, decision)
            evidence_items = svc.append_agent_evidence(evidence_items, observation.evidence_items)
            observation_summary = observation.summary
            observation_status = "completed"
            observation_content = observation.content
        except (ToolError, httpx.HTTPError, ValueError, ZeroDivisionError) as exc:
            error_text = (
                str(exc.details.get("error") or exc.message)
                if isinstance(exc, ToolError)
                else str(exc)
            )
            observation = AgentToolObservation(
                tool_name=decision.action,
                summary=f"工具调用失败：{error_text}",
                content=f"工具 {decision.action} 调用失败：{error_text}",
                evidence_items=[],
                metadata={"error": error_text},
            )
            observation_summary = observation.summary
            observation_status = "failed"
            observation_content = observation.content
        #保存工具结果
        history.append(
            {
                "kind": "observation",
                "step": step_number,
                "tool": observation.tool_name,
                "summary": observation.summary,
                "content": observation.content[:1200],
                "metadata": observation.metadata,
                "evidence_labels": [item.label for item in evidence_items],
            }
        )
        append_step(
            PlanExecutionStep(
                step_id=f"agent-step-{step_number}-observation",
                task_id="task-2",
                title=f"Observation: {observation.tool_name}",
                action="agent_observation",
                summary=f"{observation_summary} {svc.compact_text(observation_content, 220)}",
                status=observation_status,
                evidence_labels=[item.label for item in evidence_items],
            )
        )
    #如果还没有最终答案，则尝试生成
    if not final_text.strip():
        final_text, synthesized = await asyncio.to_thread(
            svc.synthesize_agent_answer,
            request,
            mode="agent_loop",
            final_text="",
            history=history,
            evidence_items=evidence_items,
        )
        append_step(
            PlanExecutionStep(
                step_id="agent-final-synthesis",
                task_id="task-4",
                title="Agent final synthesis" if synthesized else "Agent final fallback",
                action="agent_final",
                summary=svc.compact_text(final_text, 260),
                evidence_labels=[item.label for item in evidence_items],
            )
        )
    retrieval = RetrieveResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        retrieval_mode="agent_tool_loop",
        evidence_items=evidence_items,
    )
    answer_text = final_text.strip()
    direct_fallback_used = False
    if svc.agent_should_use_direct_llm_fallback(answer_text, history, evidence_items):
        fallback = await asyncio.to_thread(
            svc.try_direct_llm_answer,
            request,
            reason="agent tools did not produce usable evidence or answer",
            packed_context=context.packed_context,
            observations=history,
        )
        if fallback:
            answer_text = fallback
            direct_fallback_used = True
            append_step(
                PlanExecutionStep(
                    step_id="agent-direct-llm-fallback",
                    task_id="task-4",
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
        citations=[] if direct_fallback_used else svc.citations_from_evidence(evidence_items),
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


async def run_agent_research(db: Session, request: TurnScopedRequest) -> Any:
    from backend.research_agent.actions.research import run_agent_research as research_run_agent_research

    return await research_run_agent_research(db, request)


async def stream_agent_events(db: Session, request: TurnScopedRequest) -> AsyncIterator[dict[str, object]]:
    from backend.research_agent.actions.research import stream_agent_events as research_stream_agent_events

    async for event in research_stream_agent_events(db, request):
        yield event

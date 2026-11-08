from __future__ import annotations

import json

from backend.research_agent.config import settings
from backend.research_agent.context.models import PlanTasksResponse, ResearchTask, TurnScopedRequest


def agent_plan(request: TurnScopedRequest) -> PlanTasksResponse:
    """Create the UI-facing outline for the native tool-calling loop."""
    tasks = [
        ResearchTask(
            task_id="task-1",
            title="Plan next action",
            goal="理解用户目标，并由模型决定是否调用工具。",
            task_type="agent_reason",
            output_key="agent_action",
        ),
        ResearchTask(
            task_id="task-2",
            title="Execute tool",
            goal="执行模型请求的原生工具调用，并记录 observation。",
            task_type="agent_tool",
            depends_on=["task-1"],
            output_key="observation",
        ),
        ResearchTask(
            task_id="task-3",
            title="Final answer",
            goal="基于工具观察生成最终回答。",
            task_type="synthesize",
            depends_on=["task-2"],
            output_key="final_answer",
        ),
    ]
    return PlanTasksResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        planner_mode="agent_native_tool_loop",
        plan_summary=(
            f"Agent 使用最多 {settings.agent_max_steps} 轮原生 Tool Calling，"
            "由模型自主选择已注册工具并根据结果继续推理。"
        ),
        search_queries=[request.user_query],
        tasks=tasks,
    )


def agent_history_text(history: list[dict[str, object]]) -> str:
    """Serialize recent observations for answer fallback helpers."""
    if not history:
        return "[]"
    return json.dumps(history[-8:], ensure_ascii=False, default=str)


def summarize_agent_observations(history: list[dict[str, object]]) -> str:
    observations = [
        str(item.get("content") or item.get("summary") or "")
        for item in history
        if item.get("kind") == "observation"
    ]
    if not observations:
        return "当前没有足够的工具观察结果。"
    return "\n\n".join(observations[-3:])

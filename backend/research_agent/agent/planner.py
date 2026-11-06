from __future__ import annotations

import json
import logging
import re

import httpx

from backend.research_agent.agent.schemas import AgentDecision
from backend.research_agent.agent.tools import agent_tool_catalog_payload
from backend.research_agent.config import settings
from backend.research_agent.context.models import BuildContextResponse, PlanTasksResponse, ResearchTask, TurnScopedRequest


logger = logging.getLogger("uvicorn.error")


def agent_plan(request: TurnScopedRequest) -> PlanTasksResponse:
    tasks = [
        ResearchTask(
            task_id="task-1",
            title="Plan next action",
            goal="理解用户目标，选择下一步工具或最终回答。",
            task_type="agent_reason",
            output_key="agent_action",
        ),
        ResearchTask(
            task_id="task-2",
            title="Execute tool",
            goal="按结构化参数调用工具，并记录 observation。",
            task_type="agent_tool",
            depends_on=["task-1"],
            output_key="observation",
        ),
        ResearchTask(
            task_id="task-3",
            title="Decide continuation",
            goal="根据 observation 决定继续调用工具、纠错或结束。",
            task_type="agent_loop",
            depends_on=["task-2"],
            output_key="next_step",
        ),
        ResearchTask(
            task_id="task-4",
            title="Final answer",
            goal="基于所有工具观察生成最终回答。",
            task_type="synthesize",
            depends_on=["task-3"],
            output_key="final_answer",
        ),
    ]
    return PlanTasksResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        planner_mode="agent_loop",
        plan_summary=(
            f"Agent 使用最多 {settings.agent_max_steps} 步 Plan-Act-Observe 循环，"
            "可在 local_rag_search、weather_lookup、public_web_search、memory、TODO、asset、calculator 工具之间自主选择。"
        ),
        search_queries=[request.user_query],
        tasks=tasks,
    )


def agent_history_text(history: list[dict[str, object]]) -> str:
    if not history:
        return "[]"
    return json.dumps(history[-8:], ensure_ascii=False, default=str)


#重点看这个
def llm_agent_next_step(
    request: TurnScopedRequest,
    context: BuildContextResponse,
    history: list[dict[str, object]],
) -> AgentDecision:
    from backend.research_agent.actions.services import extract_json_object, llm_headers

    #调用API，得到HTTP响应对象
    response = httpx.post(
        f"{settings.llm_api_base.rstrip('/')}/chat/completions",
        headers=llm_headers(),
        json={
            "model": settings.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是 Research Copilot 的多步工具调用 Agent。"
                        "你只能返回一个 JSON 对象，不要 Markdown，不要解释。"
                        "如果还需要信息，选择一个工具；如果已经足够，action 使用 final_answer。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "可用工具：\n"
                        f"{json.dumps(agent_tool_catalog_payload(), ensure_ascii=False)}\n\n"
                        "输出 JSON schema：\n"
                        "{"
                        '"thought": "简短思考", '
                        '"action": "工具名或 final_answer", '
                        '"arguments": {"参数名": "参数值"}'
                        "}\n\n"
                        "约束：\n"
                        "- 每一步只能选择一个 action。\n"
                        "- 需要实时天气时用 weather_lookup，不要用旧记忆替代。\n"
                        "- 需要本地资料证据时用 local_rag_search。\n"
                        "- 需要创建任务时用 todo_create。\n"
                        "- final_answer 的 arguments 必须包含 answer 字段。\n"
                        "- 工具失败或证据不足时可以换工具重试。\n\n"
                        f"用户问题：{request.user_query}\n\n"
                        f"项目上下文：\n{context.packed_context[:3000]}\n\n"
                        f"已有步骤和 observations：\n{agent_history_text(history)}"
                    ),
                },
            ],
            "temperature": 0.1,
            "max_tokens": 700,
        },
        timeout=60.0,
    )
    #检查请求是否成功（状态码200）
    response.raise_for_status()
    #从响应体中提取LLM生成的文本内容
    content = str(response.json()["choices"][0]["message"]["content"]).strip()
    return agent_decision_from_payload(json.loads(extract_json_object(content)))


def agent_decision_from_payload(payload: dict[str, object]) -> AgentDecision:
    action = str(payload.get("action") or "").strip()
    if not action:
        raise ValueError("Agent decision missing action")
    arguments = payload.get("arguments") or {}
    if not isinstance(arguments, dict):
        raise ValueError("Agent decision arguments must be an object")
    return AgentDecision(
        thought=str(payload.get("thought") or "").strip(),
        action=normalize_agent_action(action),
        arguments=dict(arguments),
    )


def normalize_agent_action(action: str) -> str:
    aliases = {
        "finish": "final_answer",
        "final": "final_answer",
        "answer": "final_answer",
        "rag": "local_rag_search",
        "search_local": "local_rag_search",
        "web_search": "public_web_search",
        "weather": "weather_lookup",
        "create_todo": "todo_create",
        "list_todo": "todo_list",
        "list_todos": "todo_list",
        "list_assets": "asset_list",
        "memory": "memory_read",
        "remember": "memory_write",
        "calculate": "calculator",
    }
    return aliases.get(action.strip().lower(), action.strip())

#和loop交互的函数
def choose_agent_next_step(
    request: TurnScopedRequest,
    context: BuildContextResponse,
    history: list[dict[str, object]],
) -> AgentDecision:
    if settings.llm_provider == "deepseek" and settings.llm_api_key:
        try:
            return llm_agent_next_step(request, context, history)
        except (httpx.HTTPError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("llm_agent_next_step_failed error=%s", exc)
    return fallback_agent_next_step(request, history)


def fallback_agent_next_step(request: TurnScopedRequest, history: list[dict[str, object]]) -> AgentDecision:
    query = request.user_query
    #如果已经调用过工具，优先收尾
    called_tools = [str(item.get("action") or "") for item in history if item.get("kind") == "action"]
    #没有历史工具调用时，关键词匹配决策
    if called_tools:
        if "weather_lookup" in called_tools and wants_todo_creation(query) and "todo_create" not in called_tools:
            return AgentDecision(
                thought="天气信息已获取，用户还要求创建 TODO。",
                action="todo_create",
                arguments={
                    "title": extract_todo_title(query),
                    "description": "由多步 Agent 根据用户请求创建。",
                    "priority": "medium",
                },
            )
        return AgentDecision(
            thought="已有 observation，生成最终回答。",
            action="final_answer",
            arguments={"answer": summarize_agent_observations(history)},
        )
    if wants_memory_write(query):
        return AgentDecision(
            thought="用户明确要求记住信息，先写入工作记忆。",
            action="memory_write",
            arguments={"key": "user_note", "content": query, "importance": 0.8},
        )
    if "记忆" in query or "刚才" in query or "记住" in query:
        return AgentDecision(thought="用户询问记忆内容。", action="memory_read", arguments={"query": query})
    if wants_todo_list(query):
        return AgentDecision(thought="用户询问 TODO 列表。", action="todo_list", arguments={})
    if wants_todo_creation(query) and not ("天气" in query or "出游" in query):
        return AgentDecision(
            thought="用户要求创建 TODO。",
            action="todo_create",
            arguments={"title": extract_todo_title(query), "description": "", "priority": "medium"},
        )
    if "资产" in query or "文档" in query or "资料" in query:
        return AgentDecision(thought="用户询问资产资料。", action="asset_list", arguments={})
    if "计算" in query or re.search(r"\d+\s*[-+*/%]", query):
        return AgentDecision(thought="用户需要算术计算。", action="calculator", arguments={"expression": extract_expression(query)})
    if any(term in query for term in ("天气", "气温", "温度", "出游", "下雨", "降水")):
        return AgentDecision(thought="用户需要实时天气或出行判断。", action="weather_lookup", arguments={"query": query})
    if any(term in query for term in ("联网", "搜索", "最新", "新闻", "官网", "公开资料")):
        return AgentDecision(thought="用户需要公开网络资料。", action="public_web_search", arguments={"query": query})
    return AgentDecision(thought="默认先检索本地知识库。", action="local_rag_search", arguments={"query": query})


def wants_todo_creation(query: str) -> bool:
    return any(term in query.lower() for term in ("todo", "待办")) and any(term in query for term in ("创建", "新建", "加入", "添加", "生成"))


def wants_todo_list(query: str) -> bool:
    return any(term in query.lower() for term in ("todo", "待办")) and any(term in query for term in ("列出", "有哪些", "查看", "列表"))


def wants_memory_write(query: str) -> bool:
    return any(term in query for term in ("记住", "请记住", "帮我记")) and not any(term in query for term in ("记住了什么", "刚才"))


def _compact_text(text: str, limit: int) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return normalized if len(normalized) <= limit else normalized[: max(limit - 1, 0)].rstrip() + "…"


def extract_todo_title(query: str) -> str:
    match = re.search(r"(?:TODO|todo|待办)[：: ]*([^，。；;\n]+)", query)
    if match:
        return _compact_text(match.group(1), 80)
    match = re.search(r"[“\"]([^”\"]+)[”\"]", query)
    if match:
        return _compact_text(match.group(1), 80)
    return _compact_text(query, 80)


def extract_expression(query: str) -> str:
    matches = re.findall(r"[0-9][0-9\s+\-*/().%]*", query)
    return max(matches, key=len).strip() if matches else query


def summarize_agent_observations(history: list[dict[str, object]]) -> str:
    observations = [
        str(item.get("content") or item.get("summary") or "")
        for item in history
        if item.get("kind") == "observation"
    ]
    if not observations:
        return "当前没有足够的工具观察结果。"
    return "\n\n".join(observations[-3:])

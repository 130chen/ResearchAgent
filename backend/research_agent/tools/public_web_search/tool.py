from __future__ import annotations

from typing import Annotated

from pydantic import Field, StringConstraints

from backend.research_agent.retrievers.live_tools import LiveToolRoute, execute_live_tool
from backend.research_agent.runtime.contracts import Tool, ToolContext, ToolInput, ToolResult


WebQuery = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=1000),
]


class PublicWebSearchInput(ToolInput):
    query: WebQuery = Field(
        default="",
        description="要在公开网络上搜索的问题；省略时使用用户当前问题。",
    )


class PublicWebSearchTool(Tool[PublicWebSearchInput]):
    name = "public_web_search"
    description = "查询公开网络摘要，适用于最新信息、官网、公开事实或用户明确要求联网搜索的问题。"
    input_model = PublicWebSearchInput
    read_only = True
    risk_level = "medium"
    tags = ("web", "freshness")
    intent = "public_web_lookup"

    def execute(self, ctx: ToolContext, args: PublicWebSearchInput) -> ToolResult:
        from backend.research_agent.actions import services as svc

        query = args.query or ctx.request.user_query
        route = LiveToolRoute(
            intent="public_web_lookup",
            skill="public_literature_lookup",
            tool_name=self.name,
            reason="Agent selected public_web_search",
            confidence=0.8,
            planner_mode="agent_loop",
        )
        live_result = execute_live_tool(route, query)
        retrieval = svc.evidence_from_live_tool(ctx.request, live_result)
        return ToolResult(
            tool_name=self.name,
            summary=f"{self.name} 返回 {len(retrieval.evidence_items)} 条来源。",
            content=live_result.answer,
            evidence_items=retrieval.evidence_items,
            metadata=live_result.metadata,
        )

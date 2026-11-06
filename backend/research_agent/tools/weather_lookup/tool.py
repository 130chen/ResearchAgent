from __future__ import annotations

from typing import Annotated

from pydantic import Field, StringConstraints

from backend.research_agent.retrievers.live_tools import LiveToolRoute, execute_live_tool
from backend.research_agent.runtime.contracts import Tool, ToolContext, ToolInput, ToolResult


WeatherQuery = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=1000),
]


class WeatherLookupInput(ToolInput):
    query: WeatherQuery = Field(
        default="",
        description="包含城市/地点的天气问题；省略时使用用户当前问题。",
    )


class WeatherLookupTool(Tool[WeatherLookupInput]):
    name = "weather_lookup"
    description = "查询实时天气事实，适用于天气、气温、降水、风速、出行或活动适宜性判断。"
    input_model = WeatherLookupInput
    read_only = True
    risk_level = "low"
    tags = ("weather", "realtime")
    intent = "realtime_weather"

    def execute(self, ctx: ToolContext, args: WeatherLookupInput) -> ToolResult:
        from backend.research_agent.actions import services as svc

        query = args.query or ctx.request.user_query
        route = LiveToolRoute(
            intent="realtime_weather",
            skill="fieldwork_context",
            tool_name=self.name,
            reason="Agent selected weather_lookup",
            confidence=0.9,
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

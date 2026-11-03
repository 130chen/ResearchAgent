from __future__ import annotations

from typing import Any

from research_agent.retrievers.live_tools import LiveToolRoute, execute_live_tool


def weather_lookup(*, db: Any, request: Any, context: Any, arguments: dict[str, object], tool_name: str) -> Any:
    del db, context
    from research_agent.actions import services as svc

    query = str(arguments.get("query") or request.user_query)
    route = LiveToolRoute(
        intent="realtime_weather",
        skill="fieldwork_context",
        tool_name=tool_name,
        reason="Agent selected weather_lookup",
        confidence=0.9,
        planner_mode="agent_loop",
    )
    return svc.observation_from_live_result(request, execute_live_tool(route, query), tool_name=tool_name)

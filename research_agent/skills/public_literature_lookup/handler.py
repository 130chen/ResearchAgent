from __future__ import annotations

from typing import Any

from research_agent.retrievers.live_tools import LiveToolRoute, execute_live_tool


def public_web_search(*, db: Any, request: Any, context: Any, arguments: dict[str, object], tool_name: str) -> Any:
    del db, context
    from research_agent.actions import services as svc

    query = str(arguments.get("query") or request.user_query)
    route = LiveToolRoute(
        intent="public_web_lookup",
        skill="public_literature_lookup",
        tool_name=tool_name,
        reason="Agent selected public_web_search",
        confidence=0.8,
        planner_mode="agent_loop",
    )
    return svc.observation_from_live_result(request, execute_live_tool(route, query), tool_name=tool_name)

from __future__ import annotations

from typing import Any


def calculator(*, db: Any, request: Any, context: Any, arguments: dict[str, object], tool_name: str) -> Any:
    del db, context
    from research_agent.actions import services as svc

    expression = str(arguments.get("expression") or svc.extract_expression(request.user_query))
    value = svc.safe_calculate(expression)
    return svc.AgentToolObservation(
        tool_name=tool_name,
        summary=f"计算表达式：{expression}",
        content=f"{expression} = {value}",
        evidence_items=[],
        metadata={"expression": expression, "value": value},
    )

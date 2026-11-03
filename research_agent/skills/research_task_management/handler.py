from __future__ import annotations

from typing import Any

from research_agent.context.models import TodoCreate


def todo_create(*, db: Any, request: Any, context: Any, arguments: dict[str, object], tool_name: str) -> Any:
    del context
    from research_agent.actions import services as svc

    title = svc.compact_text(str(arguments.get("title") or svc.extract_todo_title(request.user_query)), 160)
    description = str(arguments.get("description") or "")
    priority = str(arguments.get("priority") or "medium")
    todo = svc.create_todo(
        db,
        request.project_id,
        TodoCreate(title=title, description=description, priority=priority, status="todo"),
    )
    return svc.AgentToolObservation(
        tool_name=tool_name,
        summary=f"创建 TODO：{todo.title}",
        content=f"已创建 TODO：{todo.title}（priority={todo.priority}, id={todo.id}）",
        evidence_items=[],
        metadata={"todo_id": todo.id, "title": todo.title, "priority": todo.priority},
    )


def todo_list(*, db: Any, request: Any, context: Any, arguments: dict[str, object], tool_name: str) -> Any:
    del context
    from research_agent.actions import services as svc

    status = str(arguments.get("status") or "")
    todos = svc.list_todos(db, request.project_id)
    if status:
        todos = [todo for todo in todos if todo.status == status]
    lines = [f"- {todo.title} [{todo.status}, {todo.priority}] id={todo.id}" for todo in todos]
    return svc.AgentToolObservation(
        tool_name=tool_name,
        summary=f"读取 TODO 列表，共 {len(todos)} 条。",
        content="\n".join(lines) or "当前没有 TODO。",
        evidence_items=[],
        metadata={"count": len(todos), "status": status},
    )

from __future__ import annotations

from typing import Annotated

from pydantic import Field, StringConstraints

from backend.research_agent.runtime.contracts import Tool, ToolContext, ToolInput, ToolResult


TodoStatus = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=32),
]


class TodoListInput(ToolInput):
    status: TodoStatus = Field(
        default="",
        description="按状态过滤，例如 todo、in_progress、done；省略时列出全部。",
    )


class TodoListTool(Tool[TodoListInput]):
    name = "todo_list"
    description = "列出当前项目 TODO，适用于查看待办、进度或已完成任务。"
    input_model = TodoListInput
    read_only = True
    risk_level = "low"
    tags = ("todo", "inventory")
    intent = "todo_list"

    async def execute_async(self, ctx: ToolContext, args: TodoListInput) -> ToolResult:
        from backend.research_agent.actions.todos import list_todos

        todos = await list_todos(ctx.db, ctx.request.project_id)
        if args.status:
            todos = [todo for todo in todos if todo.status == args.status]
        if todos:
            content = "\n".join(
                f"- [{todo.status}] {todo.title}（优先级 {todo.priority}）"
                + (f"：{todo.description}" if todo.description else "")
                for todo in todos
            )
        else:
            content = "当前项目还没有 TODO。"
        return ToolResult(
            tool_name=self.name,
            summary=f"读取项目 TODO，共 {len(todos)} 条。",
            content=content,
            evidence_items=[],
            metadata={"count": len(todos), "status": args.status},
        )

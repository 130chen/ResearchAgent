from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from backend.research_agent.context.models import TodoCreate
from backend.research_agent.runtime.contracts import Tool, ToolContext, ToolInput, ToolResult


TodoTitle = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=160),
]
TodoDescription = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=500),
]
TodoPriority = Literal["low", "medium", "high"]


class TodoCreateInput(ToolInput):
    title: TodoTitle = Field(
        default="",
        description="TODO 标题；省略时从用户问题中提取。",
    )
    description: TodoDescription = Field(
        default="",
        description="TODO 的补充说明。",
    )
    priority: TodoPriority = Field(
        default="medium",
        description="优先级，只能是 low、medium 或 high。",
    )


class TodoCreateTool(Tool[TodoCreateInput]):
    name = "todo_create"
    description = "为当前项目创建 TODO，适用于用户要求记录、安排或跟进某项研究任务。"
    input_model = TodoCreateInput
    read_only = False
    risk_level = "medium"
    tags = ("todo", "side-effect")
    intent = "todo_create"

    def execute(self, ctx: ToolContext, args: TodoCreateInput) -> ToolResult:
        from backend.research_agent.actions import services as svc

        title = svc.compact_text(
            args.title or svc.extract_todo_title(ctx.request.user_query),
            160,
        )
        if not title:
            raise ValueError("TODO 标题不能为空")
        todo = svc.create_todo(
            ctx.db,
            ctx.request.project_id,
            TodoCreate(
                title=title,
                description=args.description,
                priority=args.priority,
            ),
        )
        return ToolResult(
            tool_name=self.name,
            summary=f"创建 TODO：{todo.title}",
            content=f"已创建 TODO：{todo.title}（优先级 {todo.priority}）",
            evidence_items=[],
            metadata={
                "todo_id": todo.id,
                "title": todo.title,
                "priority": todo.priority,
            },
        )

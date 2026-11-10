from __future__ import annotations

from typing import Annotated

from pydantic import Field, StringConstraints

from backend.research_agent.context.db_models import WorkingMemoryItem
from backend.research_agent.runtime.contracts import Tool, ToolContext, ToolInput, ToolResult


MemoryKey = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=64),
]
MemoryContent = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=500),
]


class MemoryWriteInput(ToolInput):
    key: MemoryKey = Field(
        default="agent_note",
        description="记忆键，用于后续检索；省略时使用 agent_note",
    )
    content: MemoryContent = Field(description="要记住的内容")
    importance: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="重要程度，0 到 1 之间",
    )


class MemoryWriteTool(Tool[MemoryWriteInput]):
    name = "memory_write"
    description = "写入一条短期工作记忆，适用于用户明确要求记住某个偏好、约束或事实。"
    input_model = MemoryWriteInput
    read_only = False
    risk_level = "medium"
    tags = ("memory", "write", "side-effect")
    intent = "memory_write"

    async def execute_async(self, ctx: ToolContext, args: MemoryWriteInput) -> ToolResult:
        from backend.research_agent.memory.store import MemoryStore
        from backend.research_agent.utils.ids import make_id

        item = WorkingMemoryItem(
            id=make_id("wm"),
            project_id=ctx.request.project_id,
            session_id=ctx.request.session_id,
            sequence_id=ctx.request.sequence_id,
            memory_key=args.key,
            content=args.content,
            importance=args.importance,
            source="agent_tool",
            meta_payload={"kind": "agent_memory_write"},
        )
        await MemoryStore(ctx.db).add_working(item)
        return ToolResult(
            tool_name=self.name,
            summary=f"写入工作记忆：{args.key}",
            content=f"已记住：{args.content}",
            evidence_items=[],
            metadata={"memory_key": args.key, "importance": args.importance},
        )

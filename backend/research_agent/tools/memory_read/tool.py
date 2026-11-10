from __future__ import annotations

from typing import Annotated

from pydantic import Field, StringConstraints

from backend.research_agent.runtime.contracts import Tool, ToolContext, ToolInput, ToolResult


MemoryQuery = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=1000),
]


class MemoryReadInput(ToolInput):
    query: MemoryQuery = Field(
        default="",
        description="记忆检索问题，例如“我刚才说了什么偏好”；省略时使用用户当前问题。",
    )


class MemoryReadTool(Tool[MemoryReadInput]):
    name = "memory_read"
    description = (
        "读取当前项目的 working/episodic/semantic memory，"
        "适用于刚才说过什么、项目记住了什么、用户偏好等问题。"
    )
    input_model = MemoryReadInput
    read_only = True
    risk_level = "low"
    tags = ("memory", "context")
    intent = "memory_lookup"

    async def execute_async(self, ctx: ToolContext, args: MemoryReadInput) -> ToolResult:
        from backend.research_agent.memory.manager import build_memory_context_bundle
        from backend.research_agent.rag.query_rewrite import focused_memory_observation_text

        query = args.query or ctx.request.user_query
        bundle = await build_memory_context_bundle(
            ctx.db,
            ctx.request.project_id,
            ctx.request.session_id,
            query,
        )
        memory_text, match_count = focused_memory_observation_text(bundle, query)
        return ToolResult(
            tool_name=self.name,
            summary=f"读取项目分层记忆，筛出 {match_count} 条相关片段。",
            content=memory_text,
            evidence_items=[],
            metadata={"query": query, "match_count": match_count},
        )

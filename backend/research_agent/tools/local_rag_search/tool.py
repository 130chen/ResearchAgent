from __future__ import annotations

from typing import Annotated

from pydantic import Field, StringConstraints

from backend.research_agent.runtime.contracts import Tool, ToolContext, ToolResult, ToolInput


RagQuery = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=1000),
]


class LocalRagSearchInput(ToolInput):
    query: RagQuery = Field(
        description=(
            "要检索的问题，尽量包含关键实体、术语或需要从本地资料中确认的事实。"
        )
    )


class LocalRagSearchTool(Tool[LocalRagSearchInput]):
    """Retrieve project/global knowledge-base evidence for the agent.

    The tool only retrieves and labels evidence. Planning, deciding whether a
    second retrieval is needed, and final answer synthesis stay in the agent
    loop.
    """

    name = "local_rag_search"
    description = (
        "检索本项目/全局知识库中的论文、笔记和代码说明，返回带编号的本地证据。"
        "当问题涉及项目资料、引用、内部知识或需要证据支撑时调用。"
    )
    input_model = LocalRagSearchInput
    read_only = True
    risk_level = "low"
    tags = ("rag", "citation", "literature")
    intent = "project_evidence_lookup"

    async def execute_async(self, ctx: ToolContext, args: LocalRagSearchInput) -> ToolResult:
        return await search_local_knowledge(ctx, args.query, tool_name=self.name)

#实际执行的内容
async def search_local_knowledge(
    ctx: ToolContext,
    query: str,
    *,
    tool_name: str = "local_rag_search",
) -> ToolResult:
    from backend.research_agent.assets.operations import resolve_assets
    from backend.research_agent.rag.query_rewrite import (
        build_query_rewrite,
        query_rewrite_search_queries,
        query_rewrite_weight_map,
    )
    from backend.research_agent.rag.retrieval import hybrid_retrieve
    from backend.research_agent.rag.text import compact_text

    normalized_query = compact_text(query or ctx.request.user_query, 240)
    #拿到所有资产
    assets = await resolve_assets(ctx.db)
    #query rewrite
    query_rewrite = build_query_rewrite(normalized_query, normalized_query)
    #对rewrite后的query进行去重并且限制查询数量
    search_queries = query_rewrite_search_queries(query_rewrite)
    # 混合检索
    retrieval = hybrid_retrieve(
        ctx.request.model_copy(update={"user_query": normalized_query}),
        assets=assets,
        search_queries=search_queries,
        query_weights=query_rewrite_weight_map(query_rewrite),
    )
    lines = [
        f"[{item.label}] {item.title}: {item.snippet}"
        for item in retrieval.evidence_items
    ]
    return ToolResult(
        tool_name=tool_name,
        summary=(
            f"本地知识库通过 Query Rewrite 检索 {len(search_queries)} 条查询，"
            f"返回 {len(retrieval.evidence_items)} 条证据。"
        ),
        content="\n".join(lines) or "本地知识库没有命中证据。",
        evidence_items=retrieval.evidence_items,
        metadata={
            "query": normalized_query,
            "search_queries": search_queries,
            "query_rewrite": query_rewrite.model_dump(mode="json"),
            "retrieval_mode": retrieval.retrieval_mode,
        },
    )

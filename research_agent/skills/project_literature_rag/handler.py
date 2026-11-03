from __future__ import annotations

from typing import Any


def local_rag_search(*, db: Any, request: Any, context: Any, arguments: dict[str, object], tool_name: str) -> Any:
    del context
    from research_agent.actions import services as svc

    query = svc.compact_text(str(arguments.get("query") or request.user_query), 240)
    assets = svc.resolve_assets(db)
    query_rewrite = svc.build_query_rewrite(query, query)
    search_queries = svc.query_rewrite_search_queries(query_rewrite)
    retrieval = svc.hybrid_retrieve(
        request.model_copy(update={"user_query": query}),
        assets=assets,
        search_queries=search_queries,
        query_weights=svc.query_rewrite_weight_map(query_rewrite),
    )
    lines = [f"[{item.label}] {item.title}: {item.snippet}" for item in retrieval.evidence_items]
    return svc.AgentToolObservation(
        tool_name=tool_name,
        summary=f"本地知识库通过 Query Rewrite 检索 {len(search_queries)} 条查询，返回 {len(retrieval.evidence_items)} 条证据。",
        content="\n".join(lines) or "本地知识库没有命中证据。",
        evidence_items=retrieval.evidence_items,
        metadata={
            "query": query,
            "search_queries": search_queries,
            "query_rewrite": query_rewrite.model_dump(mode="json"),
            "retrieval_mode": retrieval.retrieval_mode,
        },
    )

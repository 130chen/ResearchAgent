from __future__ import annotations

from backend.research_agent.config import settings
from backend.research_agent.context.models import EvidenceItem, RetrieveResponse, TurnScopedRequest
from backend.research_agent.rag.ingestion import chunk_payloads
from backend.research_agent.rag.query_rewrite import is_lookup_query
from backend.research_agent.rag.text import compact_text
from backend.research_agent.rag.vector_store import get_vector_store


def merge_retrieval_hits(hit_groups: list[tuple[str, list[dict[str, object]], float]], limit: int) -> list[dict[str, object]]:
    merged: dict[str, dict[str, object]] = {}
    for query_index, (query, hits, weight) in enumerate(hit_groups, start=1):
        for rank, hit in enumerate(hits, start=1):
            chunk_id = str(hit["chunk_id"])
            boosted_score = (float(hit["score"]) * max(weight, 0.05)) + (0.02 / query_index) + (0.01 / rank)
            current = merged.get(chunk_id)
            if current is None or boosted_score > float(current["score"]):
                merged[chunk_id] = {
                    **hit,
                    "score": boosted_score,
                    "matched_query": query,
                }
    ranked = sorted(merged.values(), key=lambda item: float(item["score"]), reverse=True)
    return ranked[:limit]


def centered_context(parent_content: str, child_content: str, limit: int) -> str:
    clean_parent = " ".join(parent_content.split())
    clean_child = " ".join(child_content.split())
    if len(clean_parent) <= limit:
        return clean_parent
    pivot = clean_parent.find(clean_child[: max(min(len(clean_child), 160), 40)])
    if pivot < 0:
        return clean_parent[:limit].strip()
    start = max(pivot - (limit // 3), 0)
    end = min(start + limit, len(clean_parent))
    start = max(end - limit, 0)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean_parent) else ""
    return f"{prefix}{clean_parent[start:end].strip()}{suffix}"


def expand_child_hit_context(hit: dict[str, object], payload_by_id: dict[str, dict[str, str]]) -> dict[str, object]:
    parent_id = str(hit.get("parent_id") or "")
    parent = payload_by_id.get(parent_id)
    if not parent:
        return {**hit, "context_content": str(hit.get("content", ""))}
    context = centered_context(
        str(parent.get("content", "")),
        str(hit.get("content", "")),
        settings.asset_context_snippet_chars,
    )
    return {
        **hit,
        "context_content": context,
        "parent_title": parent.get("title", hit.get("title", "")),
        "parent_source_path": parent.get("source_path", hit.get("source_path", "")),
    }


def evidence_labels(retrieval: RetrieveResponse) -> list[str]:
    return [item.label for item in retrieval.evidence_items]


def retrieval_strength(retrieval: RetrieveResponse) -> float:
    top_score = retrieval.evidence_items[0].score if retrieval.evidence_items else 0.0
    return top_score + (0.05 * min(len(retrieval.evidence_items), settings.retrieval_limit))


def should_replan(query: str, retrieval: RetrieveResponse) -> bool:
    if not retrieval.evidence_items:
        return True
    threshold = 0.28 if is_lookup_query(query) else 0.18
    return retrieval.evidence_items[0].score < threshold

#混合检索
def hybrid_retrieve(
    request: TurnScopedRequest,
    *,
    assets: list[Asset],
    search_queries: list[str],
    query_weights: dict[str, float] | None = None,
) -> RetrieveResponse:
    payloads = chunk_payloads(assets, request.asset_ids)
    weights = query_weights or {}
    query_hits = [
        (
            search_query,
            # 调用向量数据库执行相似度搜索
            get_vector_store().search(
                search_query,
                settings.retrieval_limit,
                request.asset_ids,
                payloads,
            ),
            weights.get(search_query, 1.0),
        )
        for search_query in (search_queries or [request.user_query])
    ]
    ranked = merge_retrieval_hits(query_hits, settings.retrieval_limit)
    payload_by_id = {str(chunk["chunk_id"]): chunk for chunk in payloads}
    expanded = [expand_child_hit_context(chunk, payload_by_id) for chunk in ranked]
    evidence_items = [
        EvidenceItem(
            asset_id=str(chunk["asset_id"]),
            chunk_id=str(chunk["chunk_id"]),
            label=f"C{index}",
            title=str(chunk.get("parent_title") or chunk["title"]),
            snippet=str(chunk.get("context_content") or chunk["content"]),
            source_path=str(chunk.get("parent_source_path") or chunk["source_path"]),
            score=round(float(chunk["score"]), 4),
            tags=[
                str(chunk["asset_type"]),
                "plan",
                "hybrid",
                "child-reranked",
                "parent-context",
                compact_text(str(chunk["matched_query"]), 48),
            ],
        )
        for index, chunk in enumerate(expanded, start=1)
    ]
    return RetrieveResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        retrieval_mode=f"{settings.vector_store_provider}_plan_hybrid_rerank",
        evidence_items=evidence_items,
    )


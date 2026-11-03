from __future__ import annotations

from typing import Any

from research_agent.context.db_models import WorkingMemoryItem


def memory_read(*, db: Any, request: Any, context: Any, arguments: dict[str, object], tool_name: str) -> Any:
    del context
    from research_agent.actions import services as svc

    query = str(arguments.get("query") or request.user_query)
    bundle = svc.build_memory_context_bundle(db, request.project_id, request.session_id, query)
    memory_text, match_count = svc.focused_memory_observation_text(bundle, query)
    return svc.AgentToolObservation(
        tool_name=tool_name,
        summary=f"读取项目分层记忆，筛出 {match_count} 条相关片段。",
        content=memory_text,
        evidence_items=[],
        metadata={"query": query, "match_count": match_count},
    )


def memory_write(*, db: Any, request: Any, context: Any, arguments: dict[str, object], tool_name: str) -> Any:
    del context
    from research_agent.actions import services as svc

    key = svc.compact_text(str(arguments.get("key") or "agent_note"), 64)
    content = svc.compact_text(str(arguments.get("content") or request.user_query), 500)
    importance = svc.clamp_confidence(arguments.get("importance", 0.7))
    item = WorkingMemoryItem(
        id=svc.make_id("wm"),
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        memory_key=key,
        content=content,
        importance=importance,
        source="agent_tool",
        meta_payload={"kind": "agent_memory_write"},
    )
    db.add(item)
    db.flush()
    return svc.AgentToolObservation(
        tool_name=tool_name,
        summary=f"写入工作记忆：{key}",
        content=f"已记住：{content}",
        evidence_items=[],
        metadata={"memory_key": key, "importance": importance},
    )

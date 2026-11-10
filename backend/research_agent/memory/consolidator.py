"""Working memory -> long-term (episodic / semantic) consolidation.

``MemoryConsolidator`` owns exactly one flow:

    working rows
    -> token budget check
    -> pick the oldest rows to compact
    -> LLM summary
    -> write episodic rows
    -> write semantic rows
    -> sync the semantic vector index
    -> delete the compacted working rows

It does not retrieve memories for a query (``MemoryRetriever``), build prompt
context, schedule background threads, create sessions/projects or commit
transactions. SQL stays in ``MemoryStore``; the vector index stays in
``semantic_store``.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from dataclasses import dataclass
from typing import Any

import httpx

from backend.research_agent.config import settings
from backend.research_agent.context.db_models import (
    EpisodicMemoryItem,
    SemanticMemoryFact,
    WorkingMemoryItem,
)
from backend.research_agent.memory.retriever import (
    semantic_fact_payload,
    working_memory_token_count,
    working_memory_token_total,
)
from backend.research_agent.memory.semantic_store import get_semantic_memory_store
from backend.research_agent.memory.store import MemoryStore, compact_text, make_id


# --- pure helpers ---------------------------------------------------------
# Module level so the legacy ``memory.manager`` surface can keep re-exporting
# the exact same behaviour.


def slugify(text: str, limit: int = 48) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "_", text.strip().lower()).strip("_")
    return (normalized or "item")[:limit]


def normalized_compaction_ratio() -> float:
    return min(max(settings.working_memory_compaction_ratio, 0.05), 0.9)


def llm_memory_available() -> bool:
    return settings.llm_provider == "deepseek" and bool(settings.llm_api_key)


def llm_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }


def extract_json_object(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("LLM response does not contain a JSON object")
    return stripped[start : end + 1]


def select_working_memories_for_compaction(
    items: list[WorkingMemoryItem],
) -> tuple[list[WorkingMemoryItem], int, int]:
    """Oldest-first working memories whose tokens reach the compaction target."""

    total_tokens = working_memory_token_total(items)
    threshold = max(1, settings.working_memory_token_threshold)
    if total_tokens <= threshold:
        return [], total_tokens, 0

    target_tokens = max(1, math.ceil(threshold * normalized_compaction_ratio()))
    selected: list[WorkingMemoryItem] = []
    selected_tokens = 0
    for item in items:
        selected.append(item)
        selected_tokens += working_memory_token_count(item)
        if selected_tokens >= target_tokens:
            break
    return selected, total_tokens, selected_tokens


def working_memory_payload(items: list[WorkingMemoryItem]) -> list[dict[str, Any]]:
    return [
        {
            "id": item.id,
            "memory_key": item.memory_key,
            "content": item.content,
            "kind": item.meta_payload.get("kind", ""),
            "sequence_id": item.sequence_id,
            "importance": item.importance,
            "metadata": item.meta_payload,
        }
        for item in items
    ]


def llm_summarize_working_memories(
    project_id: str,
    session_id: str,
    sequence_id: int,
    compacted_items: list[WorkingMemoryItem],
    compacted_tokens: int,
    total_tokens: int,
) -> dict[str, Any]:
    """Call the LLM once and return its parsed JSON object. Prompt unchanged."""

    payload = {
        "project_id": project_id,
        "session_id": session_id,
        "trigger_sequence_id": sequence_id,
        "compacted_tokens": compacted_tokens,
        "total_working_memory_tokens": total_tokens,
        "working_memories": working_memory_payload(compacted_items),
    }
    response = httpx.post(
        f"{settings.llm_api_base.rstrip('/')}/chat/completions",
        headers=llm_headers(),
        json={
            "model": settings.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是 Research Agent 的长期记忆整理器。"
                        "你只能返回一个 JSON 对象，不要 Markdown，不要解释。"
                        "根据输入的 working memories，提炼值得长期保存的 episodic memory 和 semantic memory。"
                        "不要对每条候选执行 ADD/UPDATE/DELETE/NOOP 判断；只输出本批应新增保存的长期记忆。"
                        "忽略寒暄、临时表述、重复内容和没有长期价值的细节。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "输出 JSON schema：\n"
                        "{"
                        '"episodic_memories": ['
                        '{"event_type": "working_memory_summary", "summary": "事件摘要", '
                        '"details": {"key": "value"}, "importance": 0.7}'
                        "], "
                        '"semantic_memories": ['
                        '{"fact_type": "fact|decision|preference|open_question|progress", '
                        '"memory_key": "stable_key", "statement": "可复用事实", '
                        '"subject": "project|user", "predicate": "关系", "object": "宾语", '
                        '"importance": 0.7, "metadata": {"key": "value"}}'
                        "]"
                        "}\n\n"
                        "输入 JSON：\n"
                        f"{json.dumps(payload, ensure_ascii=False, default=str)}"
                    ),
                },
            ],
            "temperature": 0.1,
            "max_tokens": 1200,
        },
        timeout=60.0,
    )
    response.raise_for_status()
    content = str(response.json()["choices"][0]["message"]["content"]).strip()
    data = json.loads(extract_json_object(content))
    if not isinstance(data, dict):
        raise ValueError("LLM memory summary must be a JSON object")
    return data


def coerce_importance(value: Any, default: float = 0.7) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = default
    return max(0.0, min(1.0, score))


def compaction_metadata(
    compacted_items: list[WorkingMemoryItem],
    compacted_tokens: int,
    total_tokens: int,
) -> dict[str, Any]:
    return {
        "source": "llm_working_memory_summary",
        "compacted_item_ids": [item.id for item in compacted_items],
        "compacted_memory_keys": [item.memory_key for item in compacted_items],
        "compacted_tokens": compacted_tokens,
        "total_working_memory_tokens": total_tokens,
        "compaction_ratio": normalized_compaction_ratio(),
    }


def semantic_draft_from_llm_item(
    item: dict[str, Any],
    index: int,
    metadata: dict[str, Any],
) -> dict[str, Any] | None:
    statement = compact_text(str(item.get("statement") or ""), 900)
    if not statement:
        return None
    fact_type = compact_text(str(item.get("fact_type") or "fact"), 32)
    if fact_type not in {"fact", "decision", "preference", "open_question", "progress"}:
        fact_type = "fact"
    raw_metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    return {
        "fact_type": fact_type,
        "memory_key": compact_text(str(item.get("memory_key") or f"{fact_type}_{slugify(statement)}"), 64),
        "statement": statement,
        "subject": compact_text(str(item.get("subject") or "project"), 120),
        "predicate": compact_text(str(item.get("predicate") or "long_term_memory"), 120),
        "object": compact_text(str(item.get("object") or statement), 240),
        "importance": coerce_importance(item.get("importance"), 0.72),
        "metadata": {**metadata, **raw_metadata, "llm_memory_index": index},
    }


@dataclass
class WorkingMemoryCompactionResult:
    compacted_items: list[WorkingMemoryItem]
    compacted_tokens: int = 0
    total_tokens: int = 0
    summary: str = ""
    episodic: list[EpisodicMemoryItem] | None = None
    semantic: list[SemanticMemoryFact] | None = None

    @property
    def episodic_items(self) -> list[EpisodicMemoryItem]:
        return self.episodic or []

    @property
    def semantic_items(self) -> list[SemanticMemoryFact]:
        return self.semantic or []


# 把 Working Memory 整理成 Episodic / Semantic 长期记忆
class MemoryConsolidator:
    """Turns old working memory into episodic / semantic long-term memory."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    # --- token budget -----------------------------------------------------

    def _working_token_count(self, item: WorkingMemoryItem) -> int:
        return working_memory_token_count(item)

    def _working_token_total(self, items: list[WorkingMemoryItem]) -> int:
        return working_memory_token_total(items)

    def _select_for_compaction(
        self,
        items: list[WorkingMemoryItem],
    ) -> tuple[list[WorkingMemoryItem], int, int]:
        return select_working_memories_for_compaction(items)

    # --- LLM --------------------------------------------------------------

    def _llm_available(self) -> bool:
        return llm_memory_available()

    def _llm_headers(self) -> dict[str, str]:
        return llm_headers()

    def _working_payload(self, items: list[WorkingMemoryItem]) -> list[dict[str, Any]]:
        return working_memory_payload(items)

    async def _summarize_with_llm(
        self,
        project_id: str,
        session_id: str,
        sequence_id: int,
        compacted_items: list[WorkingMemoryItem],
        compacted_tokens: int,
        total_tokens: int,
    ) -> dict[str, Any]:
        # 同步的 httpx 调用保持原样，只在事件循环外执行。
        return await asyncio.to_thread(
            llm_summarize_working_memories,
            project_id,
            session_id,
            sequence_id,
            compacted_items,
            compacted_tokens,
            total_tokens,
        )

    # --- metadata ---------------------------------------------------------

    def _compaction_metadata(
        self,
        compacted_items: list[WorkingMemoryItem],
        compacted_tokens: int,
        total_tokens: int,
    ) -> dict[str, Any]:
        return compaction_metadata(compacted_items, compacted_tokens, total_tokens)

    # --- episodic ---------------------------------------------------------

    async def _store_episodic_memories(
        self,
        project_id: str,
        session_id: str,
        sequence_id: int,
        payload: dict[str, Any],
        compacted_items: list[WorkingMemoryItem],
        compacted_tokens: int,
        total_tokens: int,
    ) -> list[EpisodicMemoryItem]:
        base_metadata = self._compaction_metadata(compacted_items, compacted_tokens, total_tokens)
        memories = payload.get("episodic_memories") or []
        if not isinstance(memories, list):
            return []
        stored: list[EpisodicMemoryItem] = []
        for index, item in enumerate(memories, start=1):
            if not isinstance(item, dict):
                continue
            summary = compact_text(str(item.get("summary") or ""), 900)
            if not summary:
                continue
            details = item.get("details") if isinstance(item.get("details"), dict) else {}
            episode = EpisodicMemoryItem(
                id=make_id("ep"),
                project_id=project_id,
                session_id=session_id,
                sequence_id=sequence_id,
                event_type=compact_text(str(item.get("event_type") or "working_memory_summary"), 48),
                summary=summary,
                details={**base_metadata, **details, "llm_memory_index": index},
                importance=coerce_importance(item.get("importance"), 0.74),
            )
            stored.append(await self.store.add_episodic(episode))
        return stored

    # --- semantic ---------------------------------------------------------

    def _semantic_draft_from_llm_item(
        self,
        item: dict[str, Any],
        index: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any] | None:
        return semantic_draft_from_llm_item(item, index, metadata)

    async def _store_semantic_memories(
        self,
        project_id: str,
        session_id: str,
        sequence_id: int,
        payload: dict[str, Any],
        compacted_items: list[WorkingMemoryItem],
        compacted_tokens: int,
        total_tokens: int,
    ) -> list[SemanticMemoryFact]:
        base_metadata = self._compaction_metadata(compacted_items, compacted_tokens, total_tokens)
        memories = payload.get("semantic_memories") or []
        if not isinstance(memories, list):
            return []
        drafts = [
            draft
            for index, item in enumerate(memories, start=1)
            if isinstance(item, dict)
            for draft in [self._semantic_draft_from_llm_item(item, index, base_metadata)]
            if draft is not None
        ]
        stored: list[SemanticMemoryFact] = []
        for draft in drafts:
            stored.append(await self.store.upsert_semantic(project_id, session_id, sequence_id, draft))
        get_semantic_memory_store().upsert_facts(project_id, [semantic_fact_payload(item) for item in stored])
        return stored

    # --- entry point ------------------------------------------------------

    async def consolidate_if_needed(
        self,
        project_id: str,
        session_id: str,
        sequence_id: int,
    ) -> WorkingMemoryCompactionResult:
        """Compact this session's working memory when it outgrows the budget."""

        items = await self.store.list_working(project_id, session_id)
        selected, total_tokens, selected_tokens = self._select_for_compaction(items)
        if not selected or not self._llm_available():
            return WorkingMemoryCompactionResult([], total_tokens=total_tokens)

        payload = await self._summarize_with_llm(
            project_id,
            session_id,
            sequence_id,
            selected,
            selected_tokens,
            total_tokens,
        )
        episodic = await self._store_episodic_memories(
            project_id,
            session_id,
            sequence_id,
            payload,
            selected,
            selected_tokens,
            total_tokens,
        )
        semantic = await self._store_semantic_memories(
            project_id,
            session_id,
            sequence_id,
            payload,
            selected,
            selected_tokens,
            total_tokens,
        )
        if not episodic and not semantic:
            return WorkingMemoryCompactionResult([], total_tokens=total_tokens)
        await self.store.delete_working(selected)
        return WorkingMemoryCompactionResult(
            compacted_items=selected,
            compacted_tokens=selected_tokens,
            total_tokens=total_tokens,
            summary="llm_working_memory_summary",
            episodic=episodic,
            semantic=semantic,
        )

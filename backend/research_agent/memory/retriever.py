"""Retrieval of the memories that should enter the agent context.

``MemoryRetriever`` answers one question only: for the current project, session
and query, which working / episodic / semantic memories should the agent see
right now?

It never writes. There is no ``db.add`` / ``db.delete`` / ``db.flush`` /
``db.commit`` here, no LLM call, no consolidation, no background thread and no
session/project mutation. Rows come from ``MemoryStore``; the semantic vector
search still comes from ``semantic_store``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from backend.research_agent.config import settings
from backend.research_agent.context.db_models import (
    EpisodicMemoryItem,
    SemanticMemoryFact,
    WorkingMemoryItem,
)
from backend.research_agent.memory.semantic_store import get_semantic_memory_store
from backend.research_agent.memory.store import MemoryStore, compact_text
from backend.research_agent.rag.ingestion.processing import token_count
from backend.research_agent.rag.text import utc_now
from backend.research_agent.rag.vector_store import tokenize


# --- pure helpers ---------------------------------------------------------
# Kept at module level so non-retriever callers (working-memory compaction,
# semantic vector upsert) reuse exactly the same arithmetic.


def normalize_datetime(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def working_memory_text(item: WorkingMemoryItem) -> str:
    return f"{item.memory_key}: {item.content}"


def working_memory_token_count(item: WorkingMemoryItem) -> int:
    return max(1, token_count(working_memory_text(item)))


def working_memory_token_total(items: list[WorkingMemoryItem]) -> int:
    return sum(working_memory_token_count(item) for item in items)


def select_working_for_context(items: list[WorkingMemoryItem]) -> list[WorkingMemoryItem]:
    """Keep the newest working memories that fit the token threshold."""

    threshold = max(1, settings.working_memory_token_threshold)
    if working_memory_token_total(items) <= threshold:
        return items
    selected: list[WorkingMemoryItem] = []
    selected_tokens = 0
    for item in reversed(items):
        item_tokens = working_memory_token_count(item)
        if selected and selected_tokens + item_tokens > threshold:
            continue
        selected.append(item)
        selected_tokens += item_tokens
        if selected_tokens >= threshold:
            break
    return list(reversed(selected))


def episodic_score(query: str, item: EpisodicMemoryItem) -> float:
    """Token overlap + recency + importance. The formula is unchanged."""

    tokens = set(tokenize(query))
    event_text = f"{item.summary} {json.dumps(item.details, ensure_ascii=False)}"
    overlap = len(tokens.intersection(tokenize(event_text)))
    age_hours = max((utc_now() - normalize_datetime(item.updated_at)).total_seconds() / 3600.0, 0.0)
    recency = 1.0 / (1.0 + age_hours / 24.0)
    return overlap + recency * 0.6 + item.importance


def semantic_fact_payload(item: SemanticMemoryFact) -> dict[str, Any]:
    """Payload shared by retrieval scoring and the semantic vector upsert."""

    return {
        "fact_id": item.id,
        "chunk_id": item.id,
        "project_id": item.project_id,
        "session_id": item.session_id or "",
        "sequence_id": item.sequence_id,
        "fact_type": item.fact_type,
        "memory_key": item.memory_key,
        "title": f"{item.fact_type}:{item.memory_key}",
        "statement": item.statement,
        "content": item.statement,
        "subject": item.subject,
        "predicate": item.predicate,
        "object": item.object,
        "importance": item.importance,
        "source": item.source,
        "metadata": item.meta_payload,
    }


@dataclass
class MemoryContextBundle:
    working_lines: list[str]
    episodic_lines: list[str]
    semantic_lines: list[str]

    @property
    def working_text(self) -> str:
        return "\n".join(self.working_lines) or "- no working memory yet"

    @property
    def episodic_text(self) -> str:
        return "\n".join(self.episodic_lines) or "- no episodic memory yet"

    @property
    def semantic_text(self) -> str:
        return "\n".join(self.semantic_lines) or "- no semantic memory yet"

    @property
    def combined_text(self) -> str:
        return "\n".join(
            [
                "### Working Memory",
                self.working_text,
                "### Episodic Memory",
                self.episodic_text,
                "### Semantic Memory",
                self.semantic_text,
            ]
        )


# 为一次用户提问挑选要放进上下文的记忆
class MemoryRetriever:
    """Selects working / episodic / semantic memory for one query."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    # --- working memory ---------------------------------------------------

    async def retrieve_working(
        self,
        project_id: str,
        session_id: str,
    ) -> list[WorkingMemoryItem]:
        """Chronological working memory of one session, trimmed to the budget."""

        items = await self.store.list_working(project_id, session_id)
        return self._select_working_for_context(items)

    def _select_working_for_context(
        self,
        items: list[WorkingMemoryItem],
    ) -> list[WorkingMemoryItem]:
        return select_working_for_context(items)

    # --- episodic memory --------------------------------------------------

    async def retrieve_episodic(
        self,
        project_id: str,
        query: str,
    ) -> list[EpisodicMemoryItem]:
        """Recent candidates, ranked by score, cut to ``episodic_memory_limit``."""

        episodes = await self.store.list_episodic(
            project_id,
            limit=max(settings.episodic_memory_limit * 4, 12),
        )
        ranked = sorted(episodes, key=lambda item: self._episodic_score(query, item), reverse=True)
        return ranked[: settings.episodic_memory_limit]

    def _episodic_score(self, query: str, item: EpisodicMemoryItem) -> float:
        return episodic_score(query, item)

    # --- semantic memory --------------------------------------------------

    async def retrieve_semantic(
        self,
        project_id: str,
        query: str,
    ) -> list[SemanticMemoryFact]:
        """SQL candidates, vector/BM25 search, re-ordered by returned fact ids."""

        facts = await self.store.list_semantic(
            project_id,
            limit=max(settings.semantic_memory_limit * 6, 24),
        )
        if not facts:
            return []
        ranked = get_semantic_memory_store().search(
            project_id,
            query,
            settings.semantic_memory_limit,
            [self._semantic_fact_payload(item) for item in facts],
        )
        if not ranked:
            return facts[: settings.semantic_memory_limit]
        fact_ids = [str(item["fact_id"]) for item in ranked]
        fact_map = {item.id: item for item in facts}
        selected = [fact_map[fact_id] for fact_id in fact_ids if fact_id in fact_map]
        return selected or facts[: settings.semantic_memory_limit]

    def _semantic_fact_payload(self, item: SemanticMemoryFact) -> dict[str, Any]:
        return semantic_fact_payload(item)

    # --- bundle -----------------------------------------------------------

    async def retrieve(
        self,
        project_id: str,
        session_id: str,
        query: str,
    ) -> MemoryContextBundle:
        """Build the memory section of the prompt for one query."""

        working = await self.retrieve_working(project_id, session_id)
        episodic = await self.retrieve_episodic(project_id, query)
        semantic = await self.retrieve_semantic(project_id, query)
        return MemoryContextBundle(
            working_lines=[f"- {item.memory_key}: {compact_text(item.content, 240)}" for item in working],
            episodic_lines=[f"- [{item.event_type}] {compact_text(item.summary, 160)}" for item in episodic],
            semantic_lines=[
                f"- {item.fact_type}.{item.memory_key}: {compact_text(item.statement, 160)}"
                for item in semantic
            ],
        )

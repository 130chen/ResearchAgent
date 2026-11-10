from __future__ import annotations

import re
import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.db_models import EpisodicMemoryItem, SemanticMemoryFact, WorkingMemoryItem
from backend.research_agent.context.models import MemoryItem, MemoryRecordResponse
from backend.research_agent.memory.consolidator import (
    MemoryConsolidator,
    WorkingMemoryCompactionResult,
)
from backend.research_agent.memory.retriever import (
    MemoryContextBundle,
    MemoryRetriever,
    semantic_fact_payload,
    select_working_for_context,
)
from backend.research_agent.memory.semantic_store import get_semantic_memory_store
from backend.research_agent.memory.store import MemoryStore
from backend.research_agent.context.models import  ConsolidateMemoryRequest,ConsolidateMemoryResponse
from backend.research_agent.context.db_models import  Todo
def make_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def compact_text(text: str, limit: int = 240) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    return clean[:limit]


def slugify(text: str, limit: int = 48) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "_", text.strip().lower()).strip("_")
    return (normalized or "item")[:limit]


def split_sentences(text: str, limit: int = 3) -> list[str]:
    pieces = [item.strip() for item in re.split(r"[。\n!?；;]+", text) if item.strip()]
    return pieces[:limit]


# --- compatibility wrappers ------------------------------------------------
# Kept under their original names; persistence now lives in MemoryStore.


async def working_memories_chronological(
    db: AsyncSession,
    project_id: str,
    session_id: str,
) -> list[WorkingMemoryItem]:
    return await MemoryStore(db).list_working(project_id, session_id)


async def store_working_memory(
    db: AsyncSession,
    project_id: str,
    session_id: str,
    sequence_id: int,
    user_query: str,
    answer: str,
    citations: list[str],
) -> list[WorkingMemoryItem]:
    return await MemoryStore(db).add_working_turn(
        project_id,
        session_id,
        sequence_id,
        user_query,
        answer,
        citations,
    )


def select_working_memories_for_context(items: list[WorkingMemoryItem]) -> list[WorkingMemoryItem]:
    return select_working_for_context(items)


async def trim_working_memory(db: AsyncSession, project_id: str, session_id: str) -> None:
    await compact_working_memory_if_needed(db, project_id, session_id, 0)


def serialize_working(item: WorkingMemoryItem) -> MemoryRecordResponse:
    return MemoryRecordResponse(
        id=item.id,
        project_id=item.project_id,
        memory_type="working",
        memory_key=item.memory_key,
        memory_value=item.content,
        source=item.source,
        session_id=item.session_id,
        sequence_id=item.sequence_id,
        importance=item.importance,
        metadata=item.meta_payload,
        updated_at=item.updated_at,
    )


def serialize_episodic(item: EpisodicMemoryItem) -> MemoryRecordResponse:
    return MemoryRecordResponse(
        id=item.id,
        project_id=item.project_id,
        memory_type="episodic",
        memory_key=item.event_type,
        memory_value=item.summary,
        source=item.source,
        session_id=item.session_id,
        sequence_id=item.sequence_id,
        importance=item.importance,
        metadata=item.details,
        updated_at=item.updated_at,
    )


def serialize_semantic(item: SemanticMemoryFact) -> MemoryRecordResponse:
    return MemoryRecordResponse(
        id=item.id,
        project_id=item.project_id,
        memory_type=f"semantic.{item.fact_type}",
        memory_key=item.memory_key,
        memory_value=item.statement,
        source=item.source,
        session_id=item.session_id,
        sequence_id=item.sequence_id,
        importance=item.importance,
        metadata=item.meta_payload,
        updated_at=item.updated_at,
    )


async def list_layered_memories(db: AsyncSession, project_id: str) -> list[MemoryRecordResponse]:
    store = MemoryStore(db)
    working = [serialize_working(item) for item in await store.list_working(project_id)]
    episodic = [serialize_episodic(item) for item in await store.list_episodic(project_id)]
    semantic = [serialize_semantic(item) for item in await store.list_semantic(project_id)]
    return sorted(working + episodic + semantic, key=lambda item: item.updated_at, reverse=True)


async def recent_working_memories(db: AsyncSession, project_id: str, session_id: str) -> list[WorkingMemoryItem]:
    return await MemoryRetriever(MemoryStore(db)).retrieve_working(project_id, session_id)


async def relevant_episodic_memories(db: AsyncSession, project_id: str, query: str) -> list[EpisodicMemoryItem]:
    return await MemoryRetriever(MemoryStore(db)).retrieve_episodic(project_id, query)


async def relevant_semantic_memories(db: AsyncSession, project_id: str, query: str) -> list[SemanticMemoryFact]:
    return await MemoryRetriever(MemoryStore(db)).retrieve_semantic(project_id, query)


# 为一次用户提问构建上下文记忆包：在回答前，把相关记忆塞进上下文
async def build_memory_context_bundle(db: AsyncSession, project_id: str, session_id: str, query: str) -> MemoryContextBundle:
    return await MemoryRetriever(MemoryStore(db)).retrieve(project_id, session_id, query)


async def store_episodic_memory(
    db: AsyncSession,
    project_id: str,
    session_id: str,
    sequence_id: int,
    user_query: str,
    answer: str,
    citations: list[str],
    todo_title: str | None = None,
) -> EpisodicMemoryItem:
    episode = EpisodicMemoryItem(
        id=make_id("ep"),
        project_id=project_id,
        session_id=session_id,
        sequence_id=sequence_id,
        event_type="research_run",
        summary=compact_text(f"{todo_title or user_query} -> {answer}", 220),
        details={
            "sequence_id": sequence_id,
            "query": user_query,
            "todo_title": todo_title or "",
            "answer_summary": compact_text(answer, 240),
            "citations": citations,
        },
        importance=0.75,
    )
    return await MemoryStore(db).add_episodic(episode)


def preference_hints(query: str) -> list[str]:
    patterns = ["优先", "尽量", "希望", "不要", "最好", "必须"]
    return [pattern for pattern in patterns if pattern in query]


def semantic_fact_drafts(user_query: str, answer: str, citations: list[str], todo_title: str | None = None) -> list[dict[str, Any]]:
    answer_sentences = split_sentences(answer, limit=3)
    drafts = [
        {
            "fact_type": "fact",
            "memory_key": f"answer_{slugify(answer_sentences[0] if answer_sentences else user_query)}",
            "statement": compact_text(answer_sentences[0] if answer_sentences else answer, 220),
            "subject": "project",
            "predicate": "latest_fact",
            "object": compact_text(answer_sentences[0] if answer_sentences else answer, 120),
            "importance": 0.72,
            "metadata": {"citations": citations},
        },
        {
            "fact_type": "open_question",
            "memory_key": f"question_{slugify(user_query)}",
            "statement": compact_text(user_query, 220),
            "subject": "project",
            "predicate": "active_question",
            "object": compact_text(user_query, 120),
            "importance": 0.66,
            "metadata": {"todo_title": todo_title or ""},
        },
    ]
    if todo_title:
        drafts.append(
            {
                "fact_type": "progress",
                "memory_key": f"todo_{slugify(todo_title)}",
                "statement": compact_text(f"Completed or advanced TODO: {todo_title}", 220),
                "subject": "project",
                "predicate": "progress",
                "object": compact_text(todo_title, 120),
                "importance": 0.7,
                "metadata": {"query": compact_text(user_query, 160)},
            }
        )
    if answer_sentences:
        drafts.append(
            {
                "fact_type": "decision",
                "memory_key": f"decision_{slugify(answer_sentences[0])}",
                "statement": compact_text(answer_sentences[0], 220),
                "subject": "project",
                "predicate": "decision",
                "object": compact_text(answer_sentences[0], 120),
                "importance": 0.78,
                "metadata": {"citations": citations},
            }
        )
    for hint in preference_hints(user_query):
        drafts.append(
            {
                "fact_type": "preference",
                "memory_key": f"preference_{slugify(hint)}",
                "statement": compact_text(user_query, 220),
                "subject": "user",
                "predicate": "preference",
                "object": hint,
                "importance": 0.74,
                "metadata": {"hint": hint},
            }
        )
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for draft in drafts:
        unique[(draft["fact_type"], draft["memory_key"])] = draft
    return list(unique.values())


async def upsert_semantic_fact(
    db: AsyncSession,
    project_id: str,
    session_id: str,
    sequence_id: int,
    draft: dict[str, Any],
) -> SemanticMemoryFact:
    return await MemoryStore(db).upsert_semantic(project_id, session_id, sequence_id, draft)


async def store_semantic_memories(
    db: AsyncSession,
    project_id: str,
    session_id: str,
    sequence_id: int,
    user_query: str,
    answer: str,
    citations: list[str],
    todo_title: str | None = None,
) -> list[SemanticMemoryFact]:
    stored: list[SemanticMemoryFact] = []
    for draft in semantic_fact_drafts(user_query, answer, citations, todo_title=todo_title):
        stored.append(await upsert_semantic_fact(db, project_id, session_id, sequence_id, draft))
    get_semantic_memory_store().upsert_facts(project_id, [semantic_fact_payload(item) for item in stored])
    return stored


# --- consolidation compatibility wrappers ---------------------------------
# The consolidation flow now lives in ``MemoryConsolidator``; the pure helpers
# are re-exported from it above. Only the db-bound names need a wrapper, so the
# historical ``memory.manager`` surface keeps working unchanged.


async def store_llm_episodic_memories(
    db: AsyncSession,
    project_id: str,
    session_id: str,
    sequence_id: int,
    payload: dict[str, Any],
    compacted_items: list[WorkingMemoryItem],
    compacted_tokens: int,
    total_tokens: int,
) -> list[EpisodicMemoryItem]:
    return await MemoryConsolidator(MemoryStore(db))._store_episodic_memories(
        project_id,
        session_id,
        sequence_id,
        payload,
        compacted_items,
        compacted_tokens,
        total_tokens,
    )


async def store_llm_semantic_memories(
    db: AsyncSession,
    project_id: str,
    session_id: str,
    sequence_id: int,
    payload: dict[str, Any],
    compacted_items: list[WorkingMemoryItem],
    compacted_tokens: int,
    total_tokens: int,
) -> list[SemanticMemoryFact]:
    return await MemoryConsolidator(MemoryStore(db))._store_semantic_memories(
        project_id,
        session_id,
        sequence_id,
        payload,
        compacted_items,
        compacted_tokens,
        total_tokens,
    )


async def compact_working_memory_if_needed(
    db: AsyncSession,
    project_id: str,
    session_id: str,
    sequence_id: int,
) -> WorkingMemoryCompactionResult:
    return await MemoryConsolidator(MemoryStore(db)).consolidate_if_needed(
        project_id,
        session_id,
        sequence_id,
    )

async def record_turn_memory(
    db: AsyncSession,
    request: ConsolidateMemoryRequest,
    *,
    todo: Todo | None = None,
) -> ConsolidateMemoryResponse:
    updates = await record_working_memory(
        db,
        request.project_id,
        request.session_id,
        request.sequence_id,
        request.user_query,
        request.answer,
        [citation.label for citation in request.citations],
        todo_title=todo.title if todo else None,
    )
    return ConsolidateMemoryResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        memory_updates=updates,
    )

async def record_working_memory(
    db: AsyncSession,
    project_id: str,
    session_id: str,
    sequence_id: int,
    user_query: str,
    answer: str,
    citations: list[str],
    todo_title: str | None = None,
) -> list[MemoryItem]:
    working = await store_working_memory(db, project_id, session_id, sequence_id, user_query, answer, citations)
    return [
        MemoryItem(
            memory_type="working",
            key=item.memory_key,
            value=item.content,
            source=item.source,
            session_id=item.session_id,
            sequence_id=item.sequence_id,
            importance=item.importance,
            metadata=item.meta_payload,
        )
        for item in working
    ]


async def consolidate_long_term_memories(
    db: AsyncSession,
    project_id: str,
    session_id: str,
    sequence_id: int,
) -> list[MemoryItem]:
    compaction = await compact_working_memory_if_needed(db, project_id, session_id, sequence_id)
    updates = [
        MemoryItem(
            memory_type="episodic",
            key=item.event_type,
            value=item.summary,
            source=item.source,
            session_id=item.session_id,
            sequence_id=item.sequence_id,
            importance=item.importance,
            metadata=item.details,
        )
        for item in compaction.episodic_items
    ]
    updates.extend(
        MemoryItem(
            memory_type=f"semantic.{item.fact_type}",
            key=item.memory_key,
            value=item.statement,
            source=item.source,
            session_id=item.session_id,
            sequence_id=item.sequence_id,
            importance=item.importance,
            metadata=item.meta_payload,
        )
        for item in compaction.semantic_items
    )
    return updates



"""SQL persistence for the layered agent memory.

``MemoryStore`` only owns relational reads and writes for working, episodic and
semantic memory. Token thresholds, compaction, relevance ranking, vector search,
LLM calls, prompt/context building and transaction commits all stay in the
callers (``memory.manager`` / ``memory.semantic_store`` / the service layer).
"""

from __future__ import annotations

import re
import uuid
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.db_models import (
    EpisodicMemoryItem,
    SemanticMemoryFact,
    WorkingMemoryItem,
)


# 只负责三层 memory 的 CRUD
def make_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def compact_text(text: str, limit: int = 240) -> str:
    return re.sub(r"\s+", " ", text).strip()[:limit]


class MemoryStore:
    """Relational persistence for working / episodic / semantic memory.

    Every method only calls ``db.add`` / ``db.delete`` / ``db.flush``. Commits
    belong to the surrounding business flow.
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    # --- working memory ---------------------------------------------------

    async def list_working(
        self,
        project_id: str,
        session_id: str | None = None,
    ) -> list[WorkingMemoryItem]:
        """Return working memory ordered by sequence, oldest first.

        ``session_id=None`` means every session of the project.
        """

        stmt = select(WorkingMemoryItem).where(WorkingMemoryItem.project_id == project_id)
        if session_id is not None:
            stmt = stmt.where(WorkingMemoryItem.session_id == session_id)
        stmt = stmt.order_by(WorkingMemoryItem.sequence_id, WorkingMemoryItem.created_at)
        result = await self.db.scalars(stmt)
        return list(result.all())

    async def add_working(self, item: WorkingMemoryItem) -> WorkingMemoryItem:
        self.db.add(item)
        await self.db.flush()
        return item

    async def add_working_turn(
        self,
        project_id: str,
        session_id: str,
        sequence_id: int,
        user_query: str,
        answer: str,
        citations: list[str],
    ) -> list[WorkingMemoryItem]:
        """Persist the query/answer pair recorded for one research turn."""

        items = [
            WorkingMemoryItem(
                id=make_id("wm"),
                project_id=project_id,
                session_id=session_id,
                sequence_id=sequence_id,
                memory_key=f"turn_{sequence_id}_query",
                content=compact_text(user_query, 240),
                importance=0.7,
                meta_payload={"kind": "query", "sequence_id": sequence_id},
            ),
            WorkingMemoryItem(
                id=make_id("wm"),
                project_id=project_id,
                session_id=session_id,
                sequence_id=sequence_id,
                memory_key=f"turn_{sequence_id}_answer",
                content=compact_text(answer, 240),
                importance=0.8,
                meta_payload={
                    "kind": "answer_summary",
                    "citations": citations,
                    "sequence_id": sequence_id,
                },
            ),
        ]
        for item in items:
            self.db.add(item)
        await self.db.flush()
        return items

    async def delete_working(self, items: list[WorkingMemoryItem]) -> None:
        """Delete the given rows. Which rows to delete is the caller's policy."""

        for item in items:
            self.db.delete(item)
        await self.db.flush()

    # --- episodic memory --------------------------------------------------

    async def list_episodic(
        self,
        project_id: str,
        limit: int | None = None,
    ) -> list[EpisodicMemoryItem]:
        """Return episodic memory of one project, newest first."""

        stmt = (
            select(EpisodicMemoryItem)
            .where(EpisodicMemoryItem.project_id == project_id)
            .order_by(desc(EpisodicMemoryItem.updated_at))
        )
        if limit is not None:
            stmt = stmt.limit(limit)
        result = await self.db.scalars(stmt)
        return list(result.all())

    async def add_episodic(self, item: EpisodicMemoryItem) -> EpisodicMemoryItem:
        self.db.add(item)
        await self.db.flush()
        return item

    # --- semantic memory --------------------------------------------------

    async def list_semantic(
        self,
        project_id: str,
        limit: int | None = None,
    ) -> list[SemanticMemoryFact]:
        """Return semantic facts of one project, newest first."""

        stmt = (
            select(SemanticMemoryFact)
            .where(SemanticMemoryFact.project_id == project_id)
            .order_by(desc(SemanticMemoryFact.updated_at))
        )
        if limit is not None:
            stmt = stmt.limit(limit)
        result = await self.db.scalars(stmt)
        return list(result.all())

    async def upsert_semantic(
        self,
        project_id: str,
        session_id: str,
        sequence_id: int,
        draft: dict[str, Any],
    ) -> SemanticMemoryFact:
        """Insert or update one fact keyed by project_id + fact_type + memory_key."""

        target = await self.db.scalar(
            select(SemanticMemoryFact).where(
                SemanticMemoryFact.project_id == project_id,
                SemanticMemoryFact.fact_type == draft["fact_type"],
                SemanticMemoryFact.memory_key == draft["memory_key"],
            )
        )
        if target is None:
            target = SemanticMemoryFact(
                id=make_id("sm"),
                project_id=project_id,
                session_id=session_id,
                sequence_id=sequence_id,
                fact_type=draft["fact_type"],
                memory_key=draft["memory_key"],
                statement=draft["statement"],
                subject=draft["subject"],
                predicate=draft["predicate"],
                object=draft["object"],
                importance=draft["importance"],
                source="runtime_api",
                meta_payload=draft["metadata"],
            )
        target.session_id = session_id
        target.sequence_id = sequence_id
        target.statement = draft["statement"]
        target.subject = draft["subject"]
        target.predicate = draft["predicate"]
        target.object = draft["object"]
        target.importance = draft["importance"]
        target.meta_payload = draft["metadata"]
        self.db.add(target)
        await self.db.flush()
        return target

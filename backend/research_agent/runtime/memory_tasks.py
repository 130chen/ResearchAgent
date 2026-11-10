"""Long-term memory background maintenance.

Moved out of ``actions.services`` as-is: the scheduling surface
(``start_long_term_memory_maintenance``) and the background entry point
(``run_long_term_memory_maintenance``). The scheduling surface now hands the
work to ``asyncio.create_task`` instead of a daemon thread, because the
database session is an ``AsyncSession`` bound to the running event loop.
"""

from __future__ import annotations

import asyncio
import logging

from backend.research_agent.context.db import AsyncSessionLocal
from backend.research_agent.context.models import MemoryItem
from backend.research_agent.memory.consolidator import (
    MemoryConsolidator,
    WorkingMemoryCompactionResult,
)
from backend.research_agent.memory.store import MemoryStore
from backend.research_agent.runs.operations import append_memory_updates_to_run

logger = logging.getLogger("uvicorn.error")

#``asyncio`` only keeps a weak reference to running tasks, so hold one here
#until the maintenance task finishes.
_background_tasks: set[asyncio.Task[None]] = set()


def _compaction_updates(result: WorkingMemoryCompactionResult) -> list[MemoryItem]:
    """Convert a compaction result into the ``memory_updates`` payload shape."""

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
        for item in result.episodic_items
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
        for item in result.semantic_items
    )
    return updates

#合并记忆长期记忆
async def run_long_term_memory_maintenance(
    project_id: str, session_id: str, sequence_id: int
) -> None:
    async with AsyncSessionLocal() as db:
        try:
            store = MemoryStore(db)
            consolidator = MemoryConsolidator(store)
            result = await consolidator.consolidate_if_needed(project_id, session_id, sequence_id)
            updates = _compaction_updates(result)
            await append_memory_updates_to_run(db, project_id, session_id, sequence_id, updates)
            if updates:
                await db.commit()
        except Exception as exc:  # pragma: no cover - background safety net
            await db.rollback()
            logger.warning(
                "long_term_memory_maintenance_failed project_id=%s session_id=%s sequence_id=%s error=%s",
                project_id,
                session_id,
                sequence_id,
                exc,
            )


def start_long_term_memory_maintenance(project_id: str, session_id: str, sequence_id: int) -> None:
    task = asyncio.create_task(
        run_long_term_memory_maintenance(project_id, session_id, sequence_id)
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)

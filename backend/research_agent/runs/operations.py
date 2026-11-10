"""Research run operations.

Only ``append_memory_updates_to_run`` lives here for now; the rest of the
ResearchRun CRUD (``run_to_detail`` / ``list_session_runs`` / ``get_run`` /
``persist_research_run``) stays in ``actions.services`` and can migrate later.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.db_models import ResearchRun
from backend.research_agent.context.models import ConsolidateMemoryResponse, MemoryItem


async def append_memory_updates_to_run(
    db: AsyncSession,
    project_id: str,
    session_id: str,
    sequence_id: int,
    updates: list[MemoryItem],
) -> None:
    """Append long-term memory updates to the run's ``memory_payload``."""

    if not updates:
        return
    run = await db.scalar(
        select(ResearchRun).where(
            ResearchRun.project_id == project_id,
            ResearchRun.session_id == session_id,
            ResearchRun.sequence_id == sequence_id,
        )
    )
    if run is None:
        return
    current = ConsolidateMemoryResponse(**run.memory_payload)
    run.memory_payload = current.model_copy(
        update={"memory_updates": current.memory_updates + updates}
    ).model_dump()
    await db.commit()

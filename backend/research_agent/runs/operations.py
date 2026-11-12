"""Research run operations.

``append_memory_updates_to_run`` lives here, together with the trace read path
(events, single event, checkpoints) used by the time-travel endpoints.  The rest
of the ResearchRun CRUD (``run_to_detail`` / ``list_session_runs`` / ``get_run`` /
``persist_research_run``) stays in ``actions.services`` and can migrate later.
"""

from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.db_models import AgentCheckpoint, AgentEvent, ResearchRun
from backend.research_agent.context.models import (
    AgentEventResponse,
    AgentTraceResponse,
    ConsolidateMemoryResponse,
    MemoryItem,
)
from backend.research_agent.runs.trace import event_to_response

logger = logging.getLogger("uvicorn.error")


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


async def list_run_events(db: AsyncSession, run_id: str) -> list[AgentEventResponse]:
    """Return every recorded event of a run, in execution order."""

    checkpoint_ids = set(
        (await db.scalars(select(AgentCheckpoint.event_id).where(AgentCheckpoint.run_id == run_id))).all()
    )
    events = (
        await db.scalars(
            select(AgentEvent).where(AgentEvent.run_id == run_id).order_by(AgentEvent.sequence_no)
        )
    ).all()
    return [event_to_response(event, has_checkpoint=event.event_id in checkpoint_ids) for event in events]


async def get_run_event(db: AsyncSession, run_id: str, event_id: str) -> AgentEventResponse:
    """Return a single event, raising ``ValueError`` when it is not in the run."""

    event = await db.scalar(
        select(AgentEvent).where(AgentEvent.event_id == event_id, AgentEvent.run_id == run_id)
    )
    if event is None:
        raise ValueError("Event not found in run")
    checkpoint = await db.scalar(
        select(AgentCheckpoint).where(AgentCheckpoint.event_id == event_id).limit(1)
    )
    return event_to_response(event, has_checkpoint=checkpoint is not None)


async def build_agent_trace(
    db: AsyncSession,
    run: ResearchRun,
    *,
    run_detail,
    parent_run,
    child_runs,
) -> AgentTraceResponse:
    return AgentTraceResponse(
        run=run_detail,
        events=await list_run_events(db, run.id),
        parent_run=parent_run,
        child_runs=child_runs,
    )


async def get_checkpoint_for_event(
    db: AsyncSession,
    run_id: str,
    event_id: str,
) -> AgentCheckpoint | None:
    """The checkpoint attached to ``event_id``, if one was taken there."""

    return await db.scalar(
        select(AgentCheckpoint)
        .where(AgentCheckpoint.run_id == run_id, AgentCheckpoint.event_id == event_id)
        .order_by(AgentCheckpoint.created_at.desc())
        .limit(1)
    )


async def get_nearest_checkpoint(
    db: AsyncSession,
    run_id: str,
    *,
    max_sequence_no: int,
) -> AgentCheckpoint | None:
    """The latest checkpoint at or before ``max_sequence_no``.

    This is what replay uses: the exact event when it has a checkpoint, else the
    closest earlier restorable state.
    """

    return await db.scalar(
        select(AgentCheckpoint)
        .join(AgentEvent, AgentEvent.event_id == AgentCheckpoint.event_id)
        .where(AgentCheckpoint.run_id == run_id, AgentEvent.sequence_no <= max_sequence_no)
        .order_by(AgentEvent.sequence_no.desc())
        .limit(1)
    )

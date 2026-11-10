"""Research run actions: one agent execution path for every user turn.

Local knowledge retrieval is no longer a top-level pipeline. It is exposed to
the agent as the ``local_rag_search`` tool (see ``backend/research_agent/tools``), so the
agent decides when to retrieve, when to call other tools, and when to answer.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import AsyncIterator

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.research_agent.actions.services import (
    consolidate_memory,
    ensure_next_sequence,
    get_chat_session,
    get_project,
    get_project_todo,
    get_run,
    persist_research_run,
    resolve_assets,
    run_to_detail,
    start_long_term_memory_maintenance,
)
from backend.research_agent.agent.context import ContextBuilder
from backend.research_agent.agent.loop import execute_agent_plan
from backend.research_agent.agent.planner import agent_plan
from backend.research_agent.config import settings
from backend.research_agent.rag.answering import attach_answer_quality
from backend.research_agent.context.db_models import ResearchRun
from backend.research_agent.context.models import (
    ConsolidateMemoryRequest,
    PlanExecutionStep,
    ResearchRunDetailResponse,
    ResearchTurnRequest,
    RunResearchResponse,
    TurnScopedRequest,
)


def _prepare_agent_context(db: Session, request: TurnScopedRequest):
    """Synchronous DB-touching prep, run off the event loop via to_thread."""

    project = get_project(db, request.project_id)
    session = get_chat_session(db, request.project_id, request.session_id)
    todo = get_project_todo(db, project.id, request.todo_id) if request.todo_id else None
    ensure_next_sequence(session, request.sequence_id)
    assets = resolve_assets(db)
    context = ContextBuilder(
        db,
        request,
        project=project,
        session=session,
        assets=assets,
        todo=todo,
    ).build()
    return project, session, todo, context


async def run_agent_research(db: Session, request: TurnScopedRequest) -> RunResearchResponse:
    project, session, todo, context = await asyncio.to_thread(_prepare_agent_context, db, request)
    #调用execute_agent_plan
    plan, retrieval, answer = await execute_agent_plan(db, request, context)
    memory = await asyncio.to_thread(
        consolidate_memory,
        db,
        ConsolidateMemoryRequest(
            project_id=request.project_id,
            session_id=request.session_id,
            sequence_id=request.sequence_id,
            user_query=request.user_query,
            asset_ids=request.asset_ids,
            todo_id=request.todo_id,
            answer=answer.answer,
            citations=answer.citations,
        ),
        todo=todo,
    )
    answer = attach_answer_quality(plan, retrieval, answer, memory)
    trace_id = f"trace-{uuid.uuid4().hex[:12]}"
    await asyncio.to_thread(
        persist_research_run,
        db,
        project=project,
        session=session,
        request=request,
        context=context,
        plan=plan,
        retrieval=retrieval,
        answer=answer,
        memory=memory,
        todo=todo,
        trace_id=trace_id,
    )
    return RunResearchResponse(
        project_id=project.id,
        session_id=session.id,
        sequence_id=request.sequence_id,
        context=context,
        plan=plan,
        retrieval=retrieval,
        answer=answer,
        memory=memory,
        trace_id=trace_id,
        meta={
            "mode": "agent_loop",
            "planner_mode": plan.planner_mode,
            "agent_max_steps": settings.agent_max_steps,
            "selected_tools": [
                step.title.replace("Observation: ", "")
                for step in plan.execution_trace
                if step.action == "agent_observation"
            ],
        },
    )


async def stream_agent_events(db: Session, request: TurnScopedRequest) -> AsyncIterator[dict[str, object]]:
    project, session, todo, context = await asyncio.to_thread(_prepare_agent_context, db, request)
    initial_plan = agent_plan(request)
    yield {"type": "plan", "plan": initial_plan.model_dump(mode="json")}
    trace_events: list[PlanExecutionStep] = []
    plan, retrieval, answer = await execute_agent_plan(db, request, context, on_step=trace_events.append)
    for step in trace_events:
        yield {"type": "trace", "step": step.model_dump(mode="json")}
    yield {
        "type": "solver_summary",
        "solver_summary": plan.solver_summary,
        "replan_count": plan.replan_count,
        "replan_reason": plan.replan_reason,
    }
    yield {"type": "answer_delta", "delta": answer.answer, "answer": answer.answer}
    memory = await asyncio.to_thread(
        consolidate_memory,
        db,
        ConsolidateMemoryRequest(
            project_id=request.project_id,
            session_id=request.session_id,
            sequence_id=request.sequence_id,
            user_query=request.user_query,
            asset_ids=request.asset_ids,
            todo_id=request.todo_id,
            answer=answer.answer,
            citations=answer.citations,
        ),
        todo=todo,
    )
    answer = attach_answer_quality(plan, retrieval, answer, memory)
    yield {"type": "answer_quality", "quality": answer.quality.model_dump(mode="json")}
    trace_id = f"trace-{uuid.uuid4().hex[:12]}"
    run = await asyncio.to_thread(
        persist_research_run,
        db,
        project=project,
        session=session,
        request=request,
        context=context,
        plan=plan,
        retrieval=retrieval,
        answer=answer,
        memory=memory,
        todo=todo,
        trace_id=trace_id,
    )
    yield {"type": "complete", "run": run_to_detail(run).model_dump(mode="json")}
    start_long_term_memory_maintenance(project.id, session.id, request.sequence_id)


async def run_research(db: Session, request: TurnScopedRequest) -> RunResearchResponse:
    """Backward-compatible alias: every turn now runs through the agent loop."""

    return await run_agent_research(db, request)


async def stream_research_events(db: Session, request: TurnScopedRequest) -> AsyncIterator[dict[str, object]]:
    """Backward-compatible alias for the unified agent stream."""

    async for event in stream_agent_events(db, request):
        yield event


async def create_and_run(
    db: Session,
    project_id: str,
    session_id: str,
    payload: ResearchTurnRequest,
) -> ResearchRunDetailResponse:
    result = await run_agent_research(
        db,
        TurnScopedRequest(
            project_id=project_id,
            session_id=session_id,
            sequence_id=payload.sequence_id,
            user_query=payload.user_query,
            asset_ids=payload.asset_ids,
            todo_id=payload.todo_id,
        ),
    )

    def _load_run():
        run = db.scalar(select(ResearchRun).where(ResearchRun.trace_id == result.trace_id))
        return get_run(db, run.id)

    return await asyncio.to_thread(_load_run)


async def create_agent_and_run(
    db: Session,
    project_id: str,
    session_id: str,
    payload: ResearchTurnRequest,
) -> ResearchRunDetailResponse:
    return await create_and_run(db, project_id, session_id, payload)

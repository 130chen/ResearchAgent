from __future__ import annotations


import re

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.db_models import ChatSession, Project, ResearchRun, Todo
from backend.research_agent.retrievers.live_tools import LiveToolResult
from backend.research_agent.memory.manager import list_layered_memories
from backend.research_agent.projects.operations import get_project, touch_project
from backend.research_agent.sessions.operations import touch_session
from backend.research_agent.utils.ids import make_id
from backend.research_agent.context.models import (
    AnswerResponse,
    BuildContextResponse,
    ConsolidateMemoryResponse,
    EvidenceItem,
    MemoryRecordResponse,
    PlanTasksResponse,
    ResearchRunDetailResponse,
    RetrieveResponse,
    TurnScopedRequest,
)

from backend.research_agent.rag.text import compact_text


def slugify(text: str) -> str:
    normalized = re.sub(r"[^\w一-鿿]+", "-", text.strip().lower())
    return normalized.strip("-")[:48] or "chunk"


async def get_chat_session(db: AsyncSession, project_id: str, session_id: str) -> ChatSession:
    session = await db.scalar(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.project_id == project_id)
    )
    if session is None:
        raise ValueError("Session not found in project")
    return session

async def get_project_todo(db: AsyncSession, project_id: str, todo_id: str) -> Todo:
    todo = await db.scalar(select(Todo).where(Todo.id == todo_id, Todo.project_id == project_id))
    if todo is None:
        raise ValueError("Todo not found in project")
    return todo

async def list_memory(db: AsyncSession, project_id: str) -> list[MemoryRecordResponse]:
    await get_project(db, project_id)
    return await list_layered_memories(db, project_id)

def run_to_detail(run: ResearchRun) -> ResearchRunDetailResponse:
    return ResearchRunDetailResponse(
        id=run.id,
        project_id=run.project_id,
        session_id=run.session_id,
        sequence_id=run.sequence_id,
        todo_id=run.todo_id,
        query=run.query,
        status=run.status,
        trace_id=run.trace_id,
        answer_text=run.answer_text,
        created_at=run.created_at,
        updated_at=run.updated_at,
        context=BuildContextResponse(**run.context_payload),
        plan=PlanTasksResponse(**run.plan_payload),
        retrieval=RetrieveResponse(**run.retrieval_payload),
        answer=AnswerResponse(**run.answer_payload),
        memory=ConsolidateMemoryResponse(**run.memory_payload),
    )

async def list_session_runs(
    db: AsyncSession, project_id: str, session_id: str
) -> list[ResearchRunDetailResponse]:
    await get_chat_session(db, project_id, session_id)
    runs = (
        await db.scalars(
            select(ResearchRun)
            .where(ResearchRun.project_id == project_id, ResearchRun.session_id == session_id)
            .order_by(ResearchRun.sequence_id)
        )
    ).all()
    return [run_to_detail(run) for run in runs]

async def get_run(db: AsyncSession, run_id: str) -> ResearchRunDetailResponse:
    run = await db.get(ResearchRun, run_id)
    if run is None:
        raise ValueError("Run not found")
    return run_to_detail(run)

def evidence_from_live_tool(
    request: TurnScopedRequest,
    result: LiveToolResult,
) -> RetrieveResponse:
    evidence_items = [
        EvidenceItem(
            asset_id="live-tool",
            chunk_id=f"live-{index}-{slugify(item.title)}",
            label=f"C{index}",
            title=item.title,
            snippet=item.snippet[:320],
            source_path=item.source_path,
            score=round(item.score, 4),
            tags=item.tags,
        )
        for index, item in enumerate(result.evidence, start=1)
    ]
    return RetrieveResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        retrieval_mode="live_tool",
        evidence_items=evidence_items,
    )

def append_agent_evidence(existing: list[EvidenceItem], new_items: list[EvidenceItem]) -> list[EvidenceItem]:
    updated = list(existing)
    for item in new_items:
        next_label = f"C{len(updated) + 1}"
        updated.append(item.model_copy(update={"label": next_label}))
    return updated

async def persist_research_run(
    db: AsyncSession,
    *,
    project: Project,
    session: ChatSession,
    request: TurnScopedRequest,
    context: BuildContextResponse,
    plan: PlanTasksResponse,
    retrieval: RetrieveResponse,
    answer: AnswerResponse,
    memory: ConsolidateMemoryResponse,
    todo: Todo | None,
    trace_id: str,
) -> ResearchRun:
    run = ResearchRun(
        id=make_id("run"),
        project_id=project.id,
        session_id=session.id,
        todo_id=request.todo_id,
        sequence_id=request.sequence_id,
        query=request.user_query,
        status="completed",
        trace_id=trace_id,
        answer_text=answer.answer,
        context_payload=context.model_dump(),
        plan_payload=plan.model_dump(),
        retrieval_payload=retrieval.model_dump(),
        answer_payload=answer.model_dump(),
        memory_payload=memory.model_dump(),
    )
    db.add(run)
    session.last_sequence_id = request.sequence_id
    session.summary = compact_text(answer.answer, 160)
    if request.sequence_id == 1 and session.title == "新会话":
        session.title = compact_text(request.user_query, 48)
    if todo:
        todo.status = "done"
        todo.last_run_id = run.id
    touch_session(session)
    touch_project(project)
    await db.commit()
    await db.refresh(run)
    return run

from __future__ import annotations


import re

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.db_models import ChatSession, Project, ResearchRun, Todo
from backend.research_agent.retrievers.live_tools import LiveToolResult
from backend.research_agent.memory.manager import list_layered_memories
from backend.research_agent.agent.planner import agent_plan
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
    RunBranchSummary,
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
        parent_run_id=run.parent_run_id,
        forked_from_event_id=run.forked_from_event_id,
        origin=run.origin or "user",
        fork_instruction=run.fork_instruction or "",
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
    run: ResearchRun | None = None,
) -> ResearchRun:
    """Write the finished turn to ``research_runs``.

    ``run`` lets a caller that already created the pending record (see
    :func:`create_pending_run`) finalize it in place instead of inserting a
    second row for the same turn.
    """

    if run is None:
        run = ResearchRun(
            id=make_id("run"),
            project_id=project.id,
            session_id=session.id,
            todo_id=request.todo_id,
            sequence_id=request.sequence_id,
            query=request.user_query,
            trace_id=trace_id,
        )
        db.add(run)

    run.status = "completed"
    run.answer_text = answer.answer
    run.context_payload = context.model_dump()
    run.plan_payload = plan.model_dump()
    run.retrieval_payload = retrieval.model_dump()
    run.answer_payload = answer.model_dump()
    run.memory_payload = memory.model_dump()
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


def _placeholder_context(request: TurnScopedRequest) -> BuildContextResponse:
    """A valid context payload for a run whose turn has not finished yet."""

    return BuildContextResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        instruction_context="",
        session_context="",
        evidence_context="",
        task_state_context="",
        memory_context="",
        packed_context="",
    )


def _placeholder_retrieval(request: TurnScopedRequest) -> RetrieveResponse:
    return RetrieveResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        evidence_items=[],
    )


def _placeholder_answer(request: TurnScopedRequest) -> AnswerResponse:
    return AnswerResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        answer="",
        citations=[],
    )


async def create_pending_run(
    db: AsyncSession,
    *,
    project: Project,
    session: ChatSession,
    request: TurnScopedRequest,
    trace_id: str,
    context: BuildContextResponse | None = None,
    plan: PlanTasksResponse | None = None,
    status: str = "running",
    origin: str = "user",
    parent_run_id: str | None = None,
    forked_from_event_id: str | None = None,
    fork_instruction: str = "",
) -> ResearchRun:
    """Create the run record *before* the agent loop starts.

    The run row is what events and checkpoints hang off, so it must exist first.
    Every detail payload is initialised to a valid empty value and overwritten by
    :func:`persist_research_run` when the turn completes; a run left in
    ``status="running"`` is therefore visible as interrupted instead of missing.
    """

    run = ResearchRun(
        id=make_id("run"),
        project_id=project.id,
        session_id=session.id,
        todo_id=request.todo_id,
        parent_run_id=parent_run_id,
        forked_from_event_id=forked_from_event_id,
        origin=origin,
        fork_instruction=fork_instruction,
        sequence_id=request.sequence_id,
        query=request.user_query,
        status=status,
        trace_id=trace_id,
        answer_text="",
        context_payload=(context or _placeholder_context(request)).model_dump(),
        plan_payload=(plan or agent_plan(request)).model_dump(),
        retrieval_payload=_placeholder_retrieval(request).model_dump(),
        answer_payload=_placeholder_answer(request).model_dump(),
        memory_payload=ConsolidateMemoryResponse(
            project_id=request.project_id,
            session_id=request.session_id,
            sequence_id=request.sequence_id,
            memory_updates=[],
        ).model_dump(),
    )
    db.add(run)
    await db.commit()
    await db.refresh(run)
    return run


async def mark_run_failed(db: AsyncSession, run: ResearchRun, *, detail: str = "") -> None:
    """Flag a run that never reached a complete answer."""

    run.status = "failed"
    if detail:
        payload = dict(run.answer_payload or {})
        payload["error"] = detail
        run.answer_payload = payload
    await db.commit()


async def get_run_record(db: AsyncSession, run_id: str) -> ResearchRun:
    """Return the ORM row, raising ``ValueError`` when it is missing."""

    run = await db.get(ResearchRun, run_id)
    if run is None:
        raise ValueError("Run not found")
    return run


def run_to_branch_summary(run: ResearchRun) -> RunBranchSummary:
    return RunBranchSummary(
        id=run.id,
        session_id=run.session_id,
        sequence_id=run.sequence_id,
        status=run.status,
        origin=run.origin or "user",
        parent_run_id=run.parent_run_id,
        forked_from_event_id=run.forked_from_event_id,
        query=run.query,
        created_at=run.created_at,
    )


async def parent_run_summary(db: AsyncSession, run: ResearchRun) -> RunBranchSummary | None:
    if not run.parent_run_id:
        return None
    parent = await db.get(ResearchRun, run.parent_run_id)
    return run_to_branch_summary(parent) if parent is not None else None


async def list_child_runs(db: AsyncSession, run_id: str) -> list[RunBranchSummary]:
    children = (
        await db.scalars(
            select(ResearchRun).where(ResearchRun.parent_run_id == run_id).order_by(ResearchRun.created_at)
        )
    ).all()
    return [run_to_branch_summary(child) for child in children]


async def resolve_root_run_id(db: AsyncSession, run: ResearchRun) -> str:
    """The run a branch family started from.

    Idempotency keys are scoped to this id, so a replay or fork recognises a
    side-effecting tool call recorded by any run in its family.
    """

    current = run
    seen: set[str] = set()
    while current.parent_run_id and current.id not in seen:
        seen.add(current.id)
        parent = await db.get(ResearchRun, current.parent_run_id)
        if parent is None:
            break
        current = parent
    return current.id

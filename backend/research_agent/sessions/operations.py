from __future__ import annotations

from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.db_models import ChatSession, ResearchRun, Todo
from backend.research_agent.context.models import (
    ChatSessionCreate,
    ChatSessionResponse,
    ChatSessionUpdate,
)
from backend.research_agent.memory.store import MemoryStore
from backend.research_agent.projects.operations import get_project, touch_project
from backend.research_agent.rag.text import utc_now
from backend.research_agent.utils.ids import make_id


async def session_to_response(db: AsyncSession, session: ChatSession) -> ChatSessionResponse:
    turn_count = await db.scalar(
        select(func.count()).select_from(ResearchRun).where(ResearchRun.session_id == session.id)
    )
    return ChatSessionResponse(
        id=session.id,
        project_id=session.project_id,
        title=session.title,
        summary=session.summary,
        status=session.status,
        last_sequence_id=session.last_sequence_id,
        turn_count=int(turn_count or 0),
        created_at=session.created_at,
        updated_at=session.updated_at,
    )


def touch_session(session: ChatSession) -> None:
    session.updated_at = utc_now()


async def list_sessions(db: AsyncSession, project_id: str) -> list[ChatSessionResponse]:
    await get_project(db, project_id)
    sessions = (
        await db.scalars(
            select(ChatSession)
            .where(ChatSession.project_id == project_id)
            .order_by(desc(ChatSession.updated_at))
        )
    ).all()
    return [await session_to_response(db, session) for session in sessions]


async def create_session(db: AsyncSession, project_id: str, payload: ChatSessionCreate) -> ChatSessionResponse:
    project = await get_project(db, project_id)
    session = ChatSession(
        id=make_id("sess"),
        project_id=project_id,
        title=payload.title,
    )
    db.add(session)
    touch_project(project)
    await db.commit()
    await db.refresh(session)
    return await session_to_response(db, session)


async def update_session(db: AsyncSession, session_id: str, payload: ChatSessionUpdate) -> ChatSessionResponse:
    session = await db.get(ChatSession, session_id)
    if session is None:
        raise ValueError("Session not found")
    for key, value in payload.model_dump(exclude_none=True).items():
        setattr(session, key, value)
    touch_project(await get_project(db, session.project_id))
    await db.commit()
    await db.refresh(session)
    return await session_to_response(db, session)


async def delete_session(db: AsyncSession, project_id: str, session_id: str) -> None:
    session = await get_chat_session(db, project_id, session_id)
    run_ids = (
        await db.scalars(select(ResearchRun.id).where(ResearchRun.session_id == session.id))
    ).all()
    if run_ids:
        todos = (
            await db.scalars(
                select(Todo).where(Todo.project_id == project_id, Todo.last_run_id.in_(run_ids))
            )
        ).all()
        for todo in todos:
            todo.last_run_id = None
    store = MemoryStore(db)
    await store.delete_working(await store.list_working(project_id, session_id))
    # 短期上下文（原始消息 + 滚动摘要 + 固定保留状态）随会话一起删除。
    from backend.research_agent.memory.short_term_store import ShortTermStore

    await ShortTermStore(db).clear_session(session_id)
    project = await get_project(db, project_id)
    await db.delete(session)
    touch_project(project)
    await db.commit()


def ensure_next_sequence(session: ChatSession, sequence_id: int) -> None:
    expected = session.last_sequence_id + 1
    if sequence_id != expected:
        raise ValueError(f"Sequence id must be {expected} for this session")


async def get_chat_session(db: AsyncSession, project_id: str, session_id: str) -> ChatSession:
    session = await db.scalar(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.project_id == project_id)
    )
    if session is None:
        raise ValueError("Session not found in project")
    return session

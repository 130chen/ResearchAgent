from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.db_models import ChatSession, Project, ResearchRun, Todo
from backend.research_agent.context.models import (
    ProjectCreate,
    ProjectResponse,
    ProjectUpdate,
)
from backend.research_agent.memory.semantic_store import get_semantic_memory_store
from backend.research_agent.rag.text import utc_now


async def _count(db: AsyncSession, model: type, project_id: str) -> int:
    stmt = select(func.count()).select_from(model).where(model.project_id == project_id)
    return int(await db.scalar(stmt) or 0)


async def project_to_response(db: AsyncSession, project: Project) -> ProjectResponse:
    return ProjectResponse(
        id=project.id,
        title=project.title,
        description=project.description,
        status=project.status,
        session_count=await _count(db, ChatSession, project.id),
        todo_count=await _count(db, Todo, project.id),
        run_count=await _count(db, ResearchRun, project.id),
        created_at=project.created_at,
        updated_at=project.updated_at,
    )


def touch_project(project: Project) -> None:
    project.updated_at = utc_now()


async def get_project(db: AsyncSession, project_id: str) -> Project:
    project = await db.get(Project, project_id)
    if project is None:
        raise ValueError("Project not found")
    return project


async def list_projects(db: AsyncSession) -> list[ProjectResponse]:
    projects = (await db.scalars(select(Project).order_by(desc(Project.updated_at)))).all()
    return [await project_to_response(db, project) for project in projects]


async def create_project(db: AsyncSession, payload: ProjectCreate) -> ProjectResponse:
    from backend.research_agent.utils.ids import make_id

    project = Project(
        id=make_id("proj"),
        title=payload.title,
        description=payload.description,
        status=payload.status,
    )
    db.add(project)
    await db.commit()
    await db.refresh(project)
    return await project_to_response(db, project)


async def update_project(db: AsyncSession, project_id: str, payload: ProjectUpdate) -> ProjectResponse:
    project = await get_project(db, project_id)
    for key, value in payload.model_dump(exclude_none=True).items():
        setattr(project, key, value)
    await db.commit()
    await db.refresh(project)
    return await project_to_response(db, project)


async def delete_project(db: AsyncSession, project_id: str) -> None:
    project = await get_project(db, project_id)
    get_semantic_memory_store().delete_project(project_id)
    await db.delete(project)
    await db.commit()

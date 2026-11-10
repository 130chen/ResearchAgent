"""TODO actions."""

from __future__ import annotations

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.db_models import Todo
from backend.research_agent.context.models import TodoCreate, TodoResponse, TodoUpdate
from backend.research_agent.projects.operations import get_project, touch_project
from backend.research_agent.utils.ids import make_id


async def list_todos(db: AsyncSession, project_id: str) -> list[TodoResponse]:
    await get_project(db, project_id)
    todos = (
        await db.scalars(
            select(Todo).where(Todo.project_id == project_id).order_by(desc(Todo.updated_at))
        )
    ).all()
    return [todo_to_response(todo) for todo in todos]


async def create_todo(db: AsyncSession, project_id: str, payload: TodoCreate) -> TodoResponse:
    project = await get_project(db, project_id)
    todo = Todo(
        id=make_id("todo"),
        project_id=project_id,
        title=payload.title,
        description=payload.description,
        status=payload.status,
        priority=payload.priority,
    )
    db.add(todo)
    touch_project(project)
    await db.commit()
    await db.refresh(todo)
    return todo_to_response(todo)


async def update_todo(db: AsyncSession, todo_id: str, payload: TodoUpdate) -> TodoResponse:
    todo = await get_todo(db, todo_id)
    for key, value in payload.model_dump(exclude_none=True).items():
        setattr(todo, key, value)
    touch_project(await get_project(db, todo.project_id))
    await db.commit()
    await db.refresh(todo)
    return todo_to_response(todo)


async def delete_todo(db: AsyncSession, todo_id: str) -> None:
    todo = await get_todo(db, todo_id)
    project = await get_project(db, todo.project_id)
    await db.delete(todo)
    touch_project(project)
    await db.commit()


def todo_to_response(todo: Todo) -> TodoResponse:
    return TodoResponse.model_validate(todo)


async def get_todo(db: AsyncSession, todo_id: str) -> Todo:
    todo = await db.get(Todo, todo_id)
    if todo is None:
        raise ValueError("Todo not found")
    return todo

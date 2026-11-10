"""TODO actions."""
from sqlalchemy.orm import Session

from backend.research_agent.actions.services import (
    get_project,
    make_id,
    touch_project,
)
from backend.research_agent.context.db_models import Todo
from backend.research_agent.context.models import TodoCreate, TodoResponse, TodoUpdate

from sqlalchemy import desc, select


def list_todos(db: Session, project_id: str) -> list[TodoResponse]:
    get_project(db, project_id)
    todos = db.scalars(
        select(Todo).where(Todo.project_id == project_id).order_by(desc(Todo.updated_at))
    ).all()
    return [todo_to_response(todo) for todo in todos]


def create_todo(db: Session, project_id: str, payload: TodoCreate) -> TodoResponse:
    project = get_project(db, project_id)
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
    db.commit()
    db.refresh(todo)
    return todo_to_response(todo)


def update_todo(db: Session, todo_id: str, payload: TodoUpdate) -> TodoResponse:
    todo = get_todo(db, todo_id)
    for key, value in payload.model_dump(exclude_none=True).items():
        setattr(todo, key, value)
    touch_project(get_project(db, todo.project_id))
    db.commit()
    db.refresh(todo)
    return todo_to_response(todo)


def delete_todo(db: Session, todo_id: str) -> None:
    todo = get_todo(db, todo_id)
    project = get_project(db, todo.project_id)
    db.delete(todo)
    touch_project(project)
    db.commit()


def todo_to_response(todo: Todo) -> TodoResponse:
    return TodoResponse.model_validate(todo)


def get_todo(db: Session, todo_id: str) -> Todo:
    todo = db.get(Todo, todo_id)
    if todo is None:
        raise ValueError("Todo not found")
    return todo

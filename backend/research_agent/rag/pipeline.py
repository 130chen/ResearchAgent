"""Small plan helpers shared by the agent execution loop."""

from __future__ import annotations

from backend.research_agent.context.models import ResearchTask


def plan_text(tasks: list[ResearchTask]) -> str:
    lines = []
    for index, task in enumerate(tasks, start=1):
        deps = f" | deps={','.join(task.depends_on)}" if task.depends_on else ""
        output = f" | output={task.output_key}" if task.output_key else ""
        lines.append(f"{index}. {task.title}: {task.goal}{deps}{output}")
    return "\n".join(lines)


def mark_tasks_completed(tasks: list[ResearchTask]) -> list[ResearchTask]:
    return [task.model_copy(update={"status": "completed"}) for task in tasks]

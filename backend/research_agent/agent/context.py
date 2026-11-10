"""Context assembly for one research turn.

``ContextBuilder`` is the single place that turns persisted state (project,
session, memories, knowledge assets) into the prompt context the agent sees.
It replaces the previously scattered chain:

- ``actions.services.build_context`` / ``recent_session_context`` /
  ``context_excerpt`` / ``asset_scope_summary``
- the per-section truncation that used to live in ``services``
- the second, hard ``packed_context[:3000]`` cut in ``agent.loop``
- the duplicated "## System Rules" / "## Current Query" sections

The system rules now live only in ``SYSTEM_PROMPT`` and the user query only in
``user_prompt``, so neither is repeated inside ``packed_context``.
"""

from __future__ import annotations

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.research_agent.agent.skills import SkillLoader
from backend.research_agent.context.db_models import Asset, ChatSession, Project, ResearchRun, Todo
from backend.research_agent.context.models import BuildContextResponse, TurnScopedRequest
from backend.research_agent.memory.manager import build_memory_context_bundle


SYSTEM_PROMPT = (
    "你是 Research Agent 的多步研究 Copilot，遵循 plan-and-solve：先定义目标，再检索证据，再结合记忆求解。"
    "你可以调用提供的工具获取信息或执行操作；需要外部信息或需要产生副作用时，调用合适的工具，"
    "信息已经足够时，直接用自然语言回答，不要调用工具。"
    "只依据工具结果和给定上下文（项目记忆与全局知识资产）回答，不要编造引用或工具结果。"
    "工具失败时，可以根据错误信息调整参数或换一种做法。"
)

NO_PRIOR_TURNS = "- no prior turns yet"
NO_TODO = "未指定 TODO"


def _one_line(text: str, limit: int) -> str:
    """Collapse whitespace and clip, without the ``未命名`` filler from compact_text."""

    return " ".join(text.split())[:limit].strip()


def _fit_lines(text: str, limit: int) -> str:
    """Keep whole lines under ``limit`` chars.

    Only the first line is hard-clipped, since dropping it entirely would empty
    the section. Empty input comes back as an empty string so callers keep their
    own section marker.
    """

    lines = [line.rstrip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return ""

    first = lines[0]
    if len(first) > limit:
        return first[:limit].rstrip()

    kept = [first]
    used = len(first)
    for line in lines[1:]:
        if used + 1 + len(line) > limit:
            break
        kept.append(line)
        used += 1 + len(line)
    return "\n".join(kept)


class ContextBuilder:
    """Builds ``BuildContextResponse`` and the agent prompt pair."""

    SESSION_LIMIT = 900
    MEMORY_LIMIT = 1000
    ASSET_LIMIT = 8
    HISTORY_TURNS = 4

    def __init__(
        self,
        db: Session,
        request: TurnScopedRequest,
        *,
        project: Project,
        session: ChatSession,
        assets: list[Asset],
        todo: Todo | None,
        workspace:str
    ) -> None:
        self.db = db
        self.request = request
        self.project = project
        self.session = session
        self.assets = assets
        self.todo = todo
        self.skills=SkillLoader(workspace)

    # --- section builders -------------------------------------------------

    def session_working_set(self) -> str:
        runs = self.db.scalars(
            select(ResearchRun)
            .where(
                ResearchRun.project_id == self.project.id,
                ResearchRun.session_id == self.session.id,
            )
            .order_by(desc(ResearchRun.sequence_id))
            .limit(self.HISTORY_TURNS)
        ).all()
        if not runs:
            return NO_PRIOR_TURNS

        lines: list[str] = []
        for run in reversed(runs):
            lines.append(f"- 用户#{run.sequence_id}: {_one_line(run.query, 120)}")
            answer = _one_line(run.answer_text, 160)
            if answer:
                lines.append(f"  助手#{run.sequence_id}: {answer}")
        return _fit_lines("\n".join(lines), self.SESSION_LIMIT) or NO_PRIOR_TURNS

    def knowledge_scope(self) -> str:
        if not self.assets:
            return "- no assets yet"
        lines = [
            f"- {asset.title} ({asset.asset_type})"
            for asset in self.assets[: self.ASSET_LIMIT]
        ]
        if len(self.assets) > self.ASSET_LIMIT:
            lines.append(f"- ...另有 {len(self.assets) - self.ASSET_LIMIT} 个资产未列出")
        return "\n".join(lines)

    def task_goal(self) -> str:
        if self.todo is not None and self.todo.description:
            return self.todo.description
        return self.request.user_query

    def todo_line(self) -> str:
        return self.todo.title if self.todo is not None else NO_TODO

    # --- assembly ---------------------------------------------------------

    def build(self) -> BuildContextResponse:
        memory_bundle = build_memory_context_bundle(
            self.db,
            self.project.id,
            self.session.id,
            self.request.user_query,
        )
        session_context = self.session_working_set()
        working_context = (
            _fit_lines(memory_bundle.working_text, self.MEMORY_LIMIT)
            or "- no working memory yet"
        )
        episodic_context = (
            _fit_lines(memory_bundle.episodic_text, self.MEMORY_LIMIT)
            or "- no episodic memory yet"
        )
        semantic_context = (
            _fit_lines(memory_bundle.semantic_text, self.MEMORY_LIMIT)
            or "- no semantic memory yet"
        )
        asset_scope = self.knowledge_scope()
        task_goal = self.task_goal()
        todo_line = self.todo_line()

        packed_context = "\n\n".join(
            [
                "## Task Goal",
                (
                    f"项目：{self.project.title}\n"
                    f"任务目标：{task_goal}\n"
                    f"当前 TODO：{todo_line}\n"
                    f"轮次：{self.request.sequence_id}"
                ),
                "## Session Working Set",
                session_context,
                "## Working Memory",
                working_context,
                "## Episodic Memory",
                episodic_context,
                "## Semantic Memory",
                semantic_context,
                "## Knowledge Scope",
                f"当前全局资产数：{len(self.assets)}\n{asset_scope}",
            ]
        )

        return BuildContextResponse(
            project_id=self.project.id,
            session_id=self.session.id,
            sequence_id=self.request.sequence_id,
            instruction_context="plan-and-solve：先定义目标，再检索证据，再结合记忆给出带引用答案。",
            session_context=session_context,
            evidence_context=f"Global assets available: {len(self.assets)}\n{asset_scope}",
            task_state_context=(
                f"Task goal: {task_goal}\nTODO: {todo_line}\nUser query: {self.request.user_query}"
            ),
            memory_context="\n\n".join(
                [
                    "Working Memory",
                    working_context,
                    "Episodic Memory",
                    episodic_context,
                    "Semantic Memory",
                    semantic_context,
                ]
            ),
            working_memory_context=working_context,
            episodic_memory_context=episodic_context,
            semantic_memory_context=semantic_context,
            packed_context=packed_context,
        )

    # --- prompts ----------------------------------------------------------

    @staticmethod
    def user_prompt(request: TurnScopedRequest, context: BuildContextResponse) -> str:
        return f"用户问题：{request.user_query}\n\n项目上下文：\n{context.packed_context}"

    def build_system_prompt(self):
        parts=[SYSTEM_PROMPT]
        with self.skills.snapshot():
            skill_summary=self.skills.build_skill_summary()
        if skill_summary:
            parts.append(skill_summary)
        return "\n\n".joins(parts)

    def messages(
        self,
        request: TurnScopedRequest,
        context: BuildContextResponse,
    ) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.build_system_prompt()},
            {"role": "user", "content": ContextBuilder.user_prompt(request, context)},
        ]

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.agent.skills import SkillLoader
from backend.research_agent.config import settings
from backend.research_agent.context.db_models import (
    Asset,
    ChatSession,
    Project,
    Todo,
)
from backend.research_agent.context.models import TurnScopedRequest
from backend.research_agent.memory.manager import build_memory_context_bundle


BUILTIN_SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"

logger = logging.getLogger("uvicorn.error")


SYSTEM_PROMPT = (
    "你是 Research Agent 的多步研究 Copilot，遵循 plan-and-solve："
    "先定义目标，再检索证据，再结合记忆求解。"
    "你可以调用提供的工具获取信息或执行操作；"
    "需要外部信息或需要产生副作用时，调用合适的工具；"
    "信息已经足够时，直接用自然语言回答，不要调用工具。"
    "只依据工具结果和给定上下文回答，不要编造引用或工具结果。"
    "工具失败时，可以根据错误信息调整参数或换一种做法。"
)

NO_WORKING_MEMORY = "- no working memory yet"


def _fit_lines(text: str, limit: int) -> str:
    lines = [
        line.rstrip()
        for line in text.strip().splitlines()
        if line.strip()
    ]

    if not lines:
        return ""

    kept: list[str] = []
    used = 0

    for line in lines:
        extra = len(line) + (1 if kept else 0)

        if used + extra > limit:
            if not kept:
                return line[:limit].rstrip()
            break

        kept.append(line)
        used += extra

    return "\n".join(kept)


class ContextBuilder:
    MEMORY_LIMIT = 1000

    def __init__(
        self,
        db: AsyncSession,
        request: TurnScopedRequest,
        *,
        project: Project,
        session: ChatSession,
        assets: list[Asset],
        todo: Todo | None,
        workspace: Path | None = None,
        builtin_skills_dir: Path | None = None,
        history: list[dict[str, object]] | None = None,
    ) -> None:
        self.db = db
        self.request = request
        self.project = project
        self.session = session
        self.assets = assets
        self.todo = todo
        self.history = list(history or [])

        self.skills = SkillLoader(
            Path(workspace or settings.workspace_dir),
            Path(builtin_skills_dir or BUILTIN_SKILLS_DIR),
        )
    #给loop.py使用的方法，构建message
    async def build_messages(self) -> list[dict[str, object]]:
        """system -> history (raw) -> current user.

        Entries keep their internal ``_st_seq`` key so the compactor can map an
        expired message to its persisted row; ``loop`` strips those keys at the
        model boundary.
        """

        messages: list[dict[str, object]] = [
            {
                "role": "system",
                "content": await self._build_system_prompt(),
            },
            *self.history,
        ]
        if not self._history_ends_with_current_user():
            messages.append(
                {
                    "role": "user",
                    "content": self.request.user_query,
                }
            )
        return messages

    def _history_ends_with_current_user(self) -> bool:
        if not self.history:
            return False
        last = self.history[-1]
        return (
            last.get("role") == "user"
            and str(last.get("content") or "") == self.request.user_query
        )

    async def _build_system_prompt(self) -> str:
        parts = [SYSTEM_PROMPT]

        skill_summary = self._skill_summary()
        if skill_summary:
            parts.append(
                "## Skills\n"
                f"{skill_summary}"
            )

        working_memory = await self._working_memory()
        parts.append(
            "## Working Memory\n"
            f"{working_memory}"
        )

        return "\n\n".join(parts)

    async def _working_memory(self) -> str:
        memory_bundle = await build_memory_context_bundle(
            self.db,
            self.project.id,
            self.session.id,
            self.request.user_query,
        )

        return (
            _fit_lines(
                memory_bundle.working_text,
                self.MEMORY_LIMIT,
            )
            or NO_WORKING_MEMORY
        )

    def _skill_summary(self) -> str:
        try:
            with self.skills.snapshot():
                return self.skills.build_skill_summary()
        except Exception as exc:
            logger.warning(
                "skill_summary_failed error=%s",
                exc,
            )
            return ""
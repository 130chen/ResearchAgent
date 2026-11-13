"""Persistence for short-term session state.

Two things live here, both independent of long-term memory:

* ``ShortTermMessage`` -- the raw session transcript (user / assistant / tool
  messages) the compactor folds into the rolling summary and deletes once it is
  covered;
* ``SessionShortTermState`` -- the rolling summary, pinned state and the
  compaction cursor.

Only SQL lives here. Trigger arithmetic, classification, tool lightening and
LLM calls belong to ``memory.compactor``.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.db_models import (
    SessionShortTermState,
    ShortTermMessage,
)
from backend.research_agent.memory.short_term import PinnedState, RollingSummary
from backend.research_agent.rag.text import utc_now
from backend.research_agent.utils.ids import make_id

logger = logging.getLogger("uvicorn.error")


class ShortTermStore:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    # --- transcript -------------------------------------------------------

    async def append_message(
        self,
        project_id: str,
        session_id: str,
        *,
        role: str,
        content: str,
        tool_call_id: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> ShortTermMessage:
        seq = await self.next_seq(session_id)
        item = ShortTermMessage(
            id=make_id("stm"),
            project_id=project_id,
            session_id=session_id,
            seq=seq,
            role=role,
            content=content or "",
            tool_call_id=tool_call_id,
            meta_payload={**(meta or {}), **({"tool_calls": tool_calls} if tool_calls else {})},
        )
        self.db.add(item)
        await self.db.flush()
        return item

    async def next_seq(self, session_id: str) -> int:
        """Monotonic per-session sequence.

        The floor is the compaction cursor, so a message written after its
        predecessors were deleted can never reuse a seq that was already folded
        into the rolling summary.
        """

        current = await self.db.scalar(
            select(func.max(ShortTermMessage.seq)).where(
                ShortTermMessage.session_id == session_id
            )
        )
        state = await self.get_state(session_id)
        floor = int(state.compacted_through_seq or 0) if state is not None else 0
        return max(int(current or 0), floor) + 1

    async def list_messages(
        self,
        session_id: str,
        *,
        after_seq: int = 0,
        limit: int | None = None,
    ) -> list[ShortTermMessage]:
        stmt = (
            select(ShortTermMessage)
            .where(
                ShortTermMessage.session_id == session_id,
                ShortTermMessage.seq > after_seq,
            )
            .order_by(ShortTermMessage.seq)
        )
        if limit is not None:
            stmt = stmt.limit(limit)
        return list((await self.db.scalars(stmt)).all())

    async def delete_messages_through(self, session_id: str, seq: int) -> int:
        if seq <= 0:
            return 0
        result = await self.db.execute(
            delete(ShortTermMessage).where(
                ShortTermMessage.session_id == session_id,
                ShortTermMessage.seq <= seq,
            )
        )
        await self.db.flush()
        return int(result.rowcount or 0)

    async def clear_session(self, session_id: str) -> None:
        await self.db.execute(
            delete(ShortTermMessage).where(ShortTermMessage.session_id == session_id)
        )
        await self.db.execute(
            delete(SessionShortTermState).where(
                SessionShortTermState.session_id == session_id
            )
        )
        await self.db.flush()

    # --- state -----------------------------------------------------------

    async def get_state(self, session_id: str) -> SessionShortTermState | None:
        return await self.db.scalar(
            select(SessionShortTermState).where(
                SessionShortTermState.session_id == session_id
            )
        )

    async def persist_state(
        self,
        *,
        session_id: str,
        project_id: str,
        pinned: PinnedState,
        summary: RollingSummary,
        compacted_through_seq: int,
        meta: dict[str, Any] | None = None,
    ) -> SessionShortTermState:
        """Write summary + pinned state and advance the cursor.

        Uses a SAVEPOINT so a failure here cannot roll back the caller's other
        pending work in the same session.
        """

        async with self.db.begin_nested():
            state = await self.get_state(session_id)
            if state is None:
                state = SessionShortTermState(
                    session_id=session_id,
                    project_id=project_id,
                    compacted_through_seq=0,
                    pinned_state={},
                    rolling_summary={},
                    meta_payload={},
                )
                self.db.add(state)
            state.project_id = project_id
            state.pinned_state = pinned.to_payload()
            state.rolling_summary = summary.to_payload()
            state.compacted_through_seq = max(
                int(state.compacted_through_seq or 0), int(compacted_through_seq)
            )
            state.summary_source_version = int(state.summary_source_version or 0) + 1
            state.meta_payload = {**(state.meta_payload or {}), **(meta or {})}
            state.updated_at = utc_now()
            await self.db.flush()
        return state

    async def persist_compaction(
        self,
        *,
        session_id: str,
        project_id: str,
        pinned: PinnedState,
        summary: RollingSummary,
        compacted_through_seq: int,
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Persist new state, then delete the raw messages it covers.

        Deletion happens strictly after the state write succeeds, in the same
        SAVEPOINT: either both land or neither does.
        """

        async with self.db.begin_nested():
            state = await self.get_state(session_id)
            if state is None:
                state = SessionShortTermState(
                    session_id=session_id,
                    project_id=project_id,
                    compacted_through_seq=0,
                    pinned_state={},
                    rolling_summary={},
                    meta_payload={},
                )
                self.db.add(state)
            state.project_id = project_id
            state.pinned_state = pinned.to_payload()
            state.rolling_summary = summary.to_payload()
            state.compacted_through_seq = max(
                int(state.compacted_through_seq or 0), int(compacted_through_seq)
            )
            state.summary_source_version = int(state.summary_source_version or 0) + 1
            state.meta_payload = {**(state.meta_payload or {}), **(meta or {})}
            state.updated_at = utc_now()
            await self.db.flush()

            if compacted_through_seq > 0:
                await self.db.execute(
                    delete(ShortTermMessage).where(
                        ShortTermMessage.session_id == session_id,
                        ShortTermMessage.seq <= compacted_through_seq,
                    )
                )
                await self.db.flush()


def messages_to_history(
    rows: Sequence[ShortTermMessage],
) -> list[dict[str, Any]]:
    """Rows -> model transcript entries, with the seq kept for cut alignment."""

    history: list[dict[str, Any]] = []
    for row in rows:
        message: dict[str, Any] = {
            "role": row.role,
            "content": row.content,
            "_st_seq": row.seq,
        }
        meta = dict(row.meta_payload or {})
        tool_calls = meta.pop("tool_calls", None)
        if tool_calls:
            message["tool_calls"] = tool_calls
        if row.tool_call_id:
            message["tool_call_id"] = row.tool_call_id
        if meta:
            message["_st_meta"] = meta
        history.append(message)
    return history


class ShortTermRuntime:
    """Turn-level facade the agent loop uses.

    All database access is wrapped: if persistence is unavailable (a test double
    or a transient DB error), the runtime disables itself and the loop keeps
    working with plain in-memory messages. Compaction never deletes anything on
    its own; that stays in ``ShortTermStore.persist_compaction``.
    """

    def __init__(self, db: AsyncSession, project_id: str, session_id: str) -> None:
        self.store = ShortTermStore(db)
        self.project_id = project_id
        self.session_id = session_id
        self.enabled = True
        self.compactor = None

    async def load_history(self) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        try:
            rows = await self.store.list_messages(self.session_id)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("short_term_load_failed session_id=%s error=%s", self.session_id, exc)
            self.enabled = False
            return []
        return messages_to_history(rows)

    async def append(
        self,
        role: str,
        content: str,
        *,
        tool_call_id: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one message to the transcript and return its model form."""

        if not self.enabled:
            message: dict[str, Any] = {"role": role, "content": content}
            if tool_call_id:
                message["tool_call_id"] = tool_call_id
            if tool_calls:
                message["tool_calls"] = tool_calls
            return message
        try:
            row = await self.store.append_message(
                self.project_id,
                self.session_id,
                role=role,
                content=content,
                tool_call_id=tool_call_id,
                tool_calls=tool_calls,
                meta=meta,
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("short_term_append_failed session_id=%s error=%s", self.session_id, exc)
            self.enabled = False
            return await self.append(
                role, content, tool_call_id=tool_call_id, tool_calls=tool_calls, meta=meta
            )
        return messages_to_history([row])[0]

    def _compactor(self):
        if self.compactor is None:
            from backend.research_agent.memory.compactor import ShortTermCompactor

            self.compactor = ShortTermCompactor(
                session_id=self.session_id,
                project_id=self.project_id,
                store=self.store,
            )
        return self.compactor

    async def compact(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        user_query: str = "",
    ) -> list[dict[str, Any]]:
        """Compact in place when the model context is close to full."""

        from backend.research_agent.memory.short_term import strip_short_term_blocks

        # A block rendered earlier in the same turn must not be summarised back
        # into the rolling summary; the persisted state already holds it.
        body = strip_short_term_blocks(messages)
        if not self.enabled:
            return body
        compactor = self._compactor()
        try:
            if not compactor.needs_compaction(body):
                return body
            await compactor.load_state()
            result = await compactor.compact_if_needed(body, user_query=user_query)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("short_term_compaction_failed session_id=%s error=%s", self.session_id, exc)
            return body
        return result.messages

    async def compose(self, messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """system -> pinned -> summary -> recent raw -> current user."""

        if not self.enabled:
            from backend.research_agent.memory.short_term import strip_internal_keys

            return strip_internal_keys(messages)
        compactor = self._compactor()
        try:
            await compactor.load_state()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("short_term_state_load_failed session_id=%s error=%s", self.session_id, exc)
        return compactor.compose(messages)

    def block_text(self, messages: Sequence[dict[str, Any]]) -> str:
        """Rendered pinned + summary block, for the run's context payload."""

        from backend.research_agent.memory.short_term import is_short_term_block

        for message in messages:
            if is_short_term_block(message):
                return str(message.get("content") or "")
        return ""

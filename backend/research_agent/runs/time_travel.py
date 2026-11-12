"""Replay and fork: restart a run from one of its checkpoints.

Both operations read the source run and write a *new* run; the source run is
never mutated.  That rule is what makes a failed replay harmless: the original
trace, answer and branch links stay exactly as they were, and the failed attempt
shows up as its own row with ``status="failed"``.

* **Replay** continues in the same session as the next turn
  (``sequence_id = session.last_sequence_id + 1``).
* **Fork** opens a fresh branch session and appends the user's new instruction
  to the restored transcript, so the model continues from the checkpoint but
  heads in a different direction.

The two differ only in where the new run lives and in whether an instruction is
appended; the execution itself is the shared loop tail in
``agent.loop._stream_loop_then_finish``.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, AsyncIterator

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.actions.services import (
    create_pending_run,
    get_chat_session,
    resolve_root_run_id,
)
from backend.research_agent.agent.loop import PreparedTurn, _stream_loop_then_finish
from backend.research_agent.context.db_models import AgentEvent, ChatSession, ResearchRun
from backend.research_agent.context.models import (
    BuildContextResponse,
    ResearchRunDetailResponse,
    TurnScopedRequest,
)
from backend.research_agent.projects.operations import get_project, touch_project
from backend.research_agent.runs.operations import (
    get_checkpoint_for_event,
    get_nearest_checkpoint,
    get_run_event,
)
from backend.research_agent.runs.trace import (
    EVENT_RESUME,
    EVENT_TOOL_RESULT,
    AgentResumeState,
    AgentTraceRecorder,
    TraceEventDraft,
    build_checkpoint_snapshot,
    resume_state_from_snapshot,
)
from backend.research_agent.utils.ids import make_id

logger = logging.getLogger("uvicorn.error")

FORK_SESSION_TITLE_PREFIX = "分支 · "


class TimeTravelError(ValueError):
    """A replay/fork request that cannot be honoured as asked."""


async def _load_run(db: AsyncSession, run_id: str) -> ResearchRun:
    run = await db.get(ResearchRun, run_id)
    if run is None:
        raise TimeTravelError("Run not found")
    return run


async def _checkpoint_snapshot(
    db: AsyncSession,
    run: ResearchRun,
    event_id: str,
) -> tuple[dict[str, Any], str]:
    """The nearest restorable snapshot at or before ``event_id``.

    The exact event's checkpoint is preferred; otherwise the latest earlier one
    is used, which is what lets a replay start from any event on the timeline
    without redoing the work that preceded the checkpoint.
    """

    event = await get_run_event(db, run.id, event_id)

    checkpoint = await get_checkpoint_for_event(db, run.id, event_id)
    if checkpoint is None:
        checkpoint = await get_nearest_checkpoint(
            db,
            run.id,
            max_sequence_no=event.sequence_no,
        )
    if checkpoint is None:
        raise TimeTravelError("No checkpoint recorded at or before this event")

    return dict(checkpoint.state_snapshot or {}), checkpoint.event_id or event_id


async def _replay_cache(db: AsyncSession, run_id: str) -> dict[str, dict[str, Any]]:
    """Recorded results of side-effecting tool calls in ``run_id``.

    Keyed by ``idempotency_key`` so the resumed loop recognises a call it has
    already performed and reuses the recorded result instead of repeating the
    side effect.
    """

    events = (
        await db.scalars(
            select(AgentEvent)
            .where(
                AgentEvent.run_id == run_id,
                AgentEvent.event_type == EVENT_TOOL_RESULT,
            )
            .order_by(AgentEvent.sequence_no)
        )
    ).all()

    cache: dict[str, dict[str, Any]] = {}
    for event in events:
        meta = dict(event.meta_payload or {})
        output = dict(event.output_payload or {})
        key = meta.get("idempotency_key")
        if not key or meta.get("read_only", True) or not output.get("ok"):
            continue
        cache[str(key)] = {
            "summary": output.get("summary", ""),
            "content": output.get("content", ""),
            "status": output.get("status", "completed"),
            "metadata": dict(output.get("metadata") or {}),
            "tool_message": output.get("tool_message", ""),
            "evidence_items": list(output.get("evidence_items") or []),
        }
    return cache


class _TimeTravelPlan:
    """Everything a replay/fork needs before the new run can be created."""

    def __init__(
        self,
        *,
        prepared: PreparedTurn,
        request: TurnScopedRequest,
        resume: AgentResumeState,
        snapshot: dict[str, Any],
        checkpoint_event_id: str,
        replay_cache: dict[str, dict[str, Any]],
        idempotency_scope: str,
    ) -> None:
        self.prepared = prepared
        self.request = request
        self.resume = resume
        self.snapshot = snapshot
        self.checkpoint_event_id = checkpoint_event_id
        self.replay_cache = replay_cache
        self.idempotency_scope = idempotency_scope


async def _prepare_time_travel(
    db: AsyncSession,
    *,
    run: ResearchRun,
    event_id: str,
    origin: str,
    instruction: str,
) -> _TimeTravelPlan:
    """Load the checkpoint and build everything the resumed loop needs."""

    if run.status == "running":
        raise TimeTravelError("Run is still executing; wait for it to finish")

    snapshot, checkpoint_event_id = await _checkpoint_snapshot(db, run, event_id)
    resume = resume_state_from_snapshot(snapshot)

    project = await get_project(db, run.project_id)

    if origin == "fork":
        # A fork never appends to the source session: the branch gets its own
        # session so both timelines stay independently readable.
        branch = ChatSession(
            id=make_id("sess"),
            project_id=project.id,
            title=f"{FORK_SESSION_TITLE_PREFIX}{run.query[:120]}",
        )
        db.add(branch)
        touch_project(project)
        await db.commit()
        await db.refresh(branch)
        target_session = branch
    else:
        target_session = await get_chat_session(db, run.project_id, run.session_id)

    snapshot_request = dict(snapshot.get("request") or {})
    user_query = instruction if origin == "fork" else (snapshot_request.get("user_query") or run.query)

    request = TurnScopedRequest(
        project_id=project.id,
        session_id=target_session.id,
        sequence_id=target_session.last_sequence_id + 1,
        user_query=user_query,
        asset_ids=list(snapshot_request.get("asset_ids") or []),
        todo_id=None,
    )

    if origin == "fork" and instruction:
        # The restored transcript ends right after the checkpoint; the new
        # instruction is the next user turn the model sees.  It goes into the
        # resume state, because that is the transcript the loop actually runs.
        resume.messages.append({"role": "user", "content": instruction})

    prepared = PreparedTurn(
        project=project,
        session=target_session,
        todo=None,
        messages=resume.messages,
        context=(
            resume.context
            or BuildContextResponse.model_validate(run.context_payload or {})
        ),
    )

    plan = _TimeTravelPlan(
        prepared=prepared,
        request=request,
        resume=resume,
        snapshot=snapshot,
        checkpoint_event_id=checkpoint_event_id,
        replay_cache=await _replay_cache(db, run.id),
        # Keys were minted under the family root, so the resumed loop must use
        # the same scope for its lookups to hit.
        idempotency_scope=await resolve_root_run_id(db, run),
    )

    logger.info(
        "time_travel_%s parent=%s requested_event=%s checkpoint_event=%s session=%s seq=%s",
        origin,
        run.id,
        event_id,
        checkpoint_event_id,
        target_session.id,
        request.sequence_id,
    )
    return plan


async def _stream_time_travel(
    db: AsyncSession,
    *,
    run: ResearchRun,
    event_id: str,
    origin: str,
    instruction: str = "",
) -> AsyncIterator[dict[str, object]]:
    """Shared body of replay and fork."""

    plan = await _prepare_time_travel(
        db,
        run=run,
        event_id=event_id,
        origin=origin,
        instruction=instruction,
    )
    prepared = plan.prepared
    request = plan.request

    new_run = await create_pending_run(
        db,
        project=prepared.project,
        session=prepared.session,
        request=request,
        trace_id=f"trace-{uuid.uuid4().hex[:12]}",
        context=prepared.context,
        origin=origin,
        parent_run_id=run.id,
        forked_from_event_id=event_id,
        fork_instruction=instruction,
    )

    # Tell the client where the branch landed before the loop starts streaming.
    yield {
        "type": "branch",
        "origin": origin,
        "parent_run_id": run.id,
        "run_id": new_run.id,
        "query": request.user_query,
        "session_id": prepared.session.id,
        "session_title": prepared.session.title,
        "sequence_id": request.sequence_id,
        "forked_from_event_id": event_id,
        "checkpoint_event_id": plan.checkpoint_event_id,
        "instruction": instruction,
    }

    yield {
        "type": "plan",
        "plan": dict(new_run.plan_payload or {}),
    }

    queue: "asyncio.Queue[dict[str, object] | None]" = asyncio.Queue()

    def emit_agent_event(payload: dict[str, object]) -> None:
        queue.put_nowait({"type": "agent_event", "event": payload})

    recorder = AgentTraceRecorder(db, new_run, request, emit=emit_agent_event)
    await recorder.start()

    # The new run is itself resumable: the state it started from becomes its
    # own first checkpoint.
    await recorder.record(
        TraceEventDraft(
            event_type=EVENT_RESUME,
            name=f"Resumed from {origin} of run {run.id}",
            input={
                "parent_run_id": run.id,
                "requested_event_id": event_id,
                "checkpoint_event_id": plan.checkpoint_event_id,
                "instruction": instruction,
            },
            output={
                "step_number": plan.snapshot.get("step_number", 0),
                "message_count": len(prepared.messages),
                "evidence_count": len(plan.resume.evidence_items),
                "tools_replayed": len(plan.replay_cache),
            },
            metadata={
                "origin": origin,
                "sequence_id": request.sequence_id,
                "session_id": prepared.session.id,
            },
        ),
        checkpoint=build_checkpoint_snapshot(
            request=request,
            messages=prepared.messages,
            history=plan.resume.history,
            evidence_items=plan.resume.evidence_items,
            trace=plan.resume.trace,
            step_number=plan.resume.step_number,
            plan=plan.resume.plan,
            final_text=plan.resume.final_text,
            context=prepared.context,
            source_run_id=run.id,
            source_event_id=event_id,
        ),
    )

    async for event in _stream_loop_then_finish(
        db,
        prepared=prepared,
        request=request,
        run=new_run,
        recorder=recorder,
        queue=queue,
        trace_id=new_run.trace_id,
        messages=prepared.messages,
        resume=plan.resume,
        replay_cache=plan.replay_cache,
        idempotency_scope=plan.idempotency_scope,
        context=prepared.context,
    ):
        yield event


async def replay_run(
    db: AsyncSession,
    run_id: str,
    event_id: str,
) -> AsyncIterator[dict[str, object]]:
    """Re-execute from ``event_id`` in a new run, reusing the recorded work."""

    run = await _load_run(db, run_id)
    async for event in _stream_time_travel(
        db,
        run=run,
        event_id=event_id,
        origin="replay",
    ):
        yield event


async def fork_run(
    db: AsyncSession,
    run_id: str,
    event_id: str,
    instruction: str,
) -> AsyncIterator[dict[str, object]]:
    """Branch a new run off ``event_id`` with a new user instruction."""

    if not instruction.strip():
        raise TimeTravelError("Fork instruction is required")
    run = await _load_run(db, run_id)
    async for event in _stream_time_travel(
        db,
        run=run,
        event_id=event_id,
        origin="fork",
        instruction=instruction.strip(),
    ):
        yield event


async def collect_time_travel(
    stream: AsyncIterator[dict[str, object]],
) -> ResearchRunDetailResponse:
    """Drain a replay/fork stream down to its persisted run (non-stream API)."""

    payload: dict[str, object] | None = None
    async for event in stream:
        if event.get("type") == "complete":
            payload = event.get("run")
    if payload is None:
        raise TimeTravelError("Time travel finished without a complete event")
    return ResearchRunDetailResponse.model_validate(payload)

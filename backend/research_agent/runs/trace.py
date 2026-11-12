"""Execution trace recording for one agent run.

Every observable step of ``_execute_tool_loop`` is written as an ``AgentEvent``,
and the state that drives the next loop iteration is snapshotted into
``AgentCheckpoint`` so a run can later be resumed without redoing earlier work.

Two invariants matter here:

* **A trace failure must never break a run.**  Every write is wrapped; the
  recorder disables itself after the first failure instead of raising into the
  agent loop.
* **No secrets in the trace.**  Payloads go through :func:`redact`, which drops
  authorization headers, API keys, passwords and bearer tokens.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.db_models import (
    AgentCheckpoint,
    AgentEvent,
    ResearchRun,
)
from backend.research_agent.context.models import (
    AgentEventResponse,
    BuildContextResponse,
    EvidenceItem,
    PlanExecutionStep,
    PlanTasksResponse,
    TurnScopedRequest,
)
from backend.research_agent.utils.ids import make_id

logger = logging.getLogger("uvicorn.error")

# Event types the timeline understands.  Kept as plain strings so older rows and
# newer clients stay compatible.
EVENT_USER_MESSAGE = "USER_MESSAGE"
EVENT_RESUME = "RESUME"
EVENT_LLM_REQUEST = "LLM_REQUEST"
EVENT_LLM_RESPONSE = "LLM_RESPONSE"
EVENT_AGENT_DECISION = "AGENT_DECISION"
EVENT_TOOL_CALL = "TOOL_CALL"
EVENT_TOOL_RESULT = "TOOL_RESULT"
EVENT_STATE_UPDATE = "STATE_UPDATE"
EVENT_ERROR = "ERROR"
EVENT_FINAL_ANSWER = "FINAL_ANSWER"
EVENT_MEMORY_WRITE = "MEMORY_WRITE"
EVENT_RUN_COMPLETED = "RUN_COMPLETED"

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(authorization|api[_-]?key|apikey|access[_-]?token|refresh[_-]?token|secret|"
    r"password|passwd|cookie|set-cookie|credential|private[_-]?key)",
    re.IGNORECASE,
)
_BEARER_PATTERN = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_URL_CREDENTIAL_PATTERN = re.compile(r"(?i)\b(mysql|postgres(?:ql)?|redis|mongodb)(\+\w+)?://[^\s:/@]+:[^\s@]+@")
_KV_SECRET_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|password|secret|access[_-]?token|llm_api_key)\b\s*[:=]\s*[^\s,;'\"]+"
)

MAX_STRING_LENGTH = 4000
MAX_LIST_ITEMS = 40
MAX_DICT_ITEMS = 60


def redact(value: Any, *, _depth: int = 0, truncate: bool = True) -> Any:
    """Return a JSON-safe copy of ``value`` with secrets removed.

    ``truncate=False`` keeps full-length strings and lists.  Checkpoint
    snapshots use it: a restore point that dropped part of the transcript would
    silently change what a replay sees, so only secrets are scrubbed there.
    """

    if _depth > 8:
        return "…"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        text = _BEARER_PATTERN.sub("Bearer ***", value)
        text = _URL_CREDENTIAL_PATTERN.sub(lambda m: f"{m.group(1)}{m.group(2) or ''}://***:***@", text)
        text = _KV_SECRET_PATTERN.sub(lambda m: f"{m.group(1)}=***", text)
        if truncate and len(text) > MAX_STRING_LENGTH:
            return text[:MAX_STRING_LENGTH] + "…"
        return text
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if truncate and index >= MAX_DICT_ITEMS:
                cleaned["…"] = f"{len(value) - MAX_DICT_ITEMS} more keys"
                break
            if _SENSITIVE_KEY_PATTERN.search(str(key)):
                cleaned[str(key)] = "***"
            else:
                cleaned[str(key)] = redact(item, _depth=_depth + 1, truncate=truncate)
        return cleaned
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        kept = items[:MAX_LIST_ITEMS] if truncate else items
        cleaned_items = [redact(item, _depth=_depth + 1, truncate=truncate) for item in kept]
        if truncate and len(items) > MAX_LIST_ITEMS:
            cleaned_items.append(f"… {len(items) - MAX_LIST_ITEMS} more")
        return cleaned_items
    return redact(str(value), _depth=_depth + 1, truncate=truncate)


def canonical_arguments(arguments: dict[str, Any]) -> str:
    """Stable JSON so the same call always yields the same idempotency key."""

    return json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)


def make_idempotency_key(scope: str, tool_name: str, arguments: dict[str, Any]) -> str:
    digest = hashlib.sha256(
        f"{scope}|{tool_name}|{canonical_arguments(arguments)}".encode("utf-8")
    ).hexdigest()
    return digest[:32]


@dataclass
class TraceEventDraft:
    """One event before it is persisted."""

    event_type: str
    name: str = ""
    input: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    token_usage: dict[str, Any] = field(default_factory=dict)
    parent_event_id: str | None = None


@dataclass
class AgentResumeState:
    """State restored from a checkpoint and injected back into the loop."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    history: list[dict[str, object]] = field(default_factory=list)
    evidence_items: list[EvidenceItem] = field(default_factory=list)
    trace: list[PlanExecutionStep] = field(default_factory=list)
    step_number: int = 0
    plan: PlanTasksResponse | None = None
    final_text: str = ""
    request: dict[str, Any] = field(default_factory=dict)
    context: BuildContextResponse | None = None
    # idempotency_key -> recorded TOOL_RESULT payload, used to replay
    # non-read-only tools without repeating their side effects.
    replay_cache: dict[str, dict[str, Any]] = field(default_factory=dict)


def event_to_response(event: AgentEvent, *, has_checkpoint: bool = False) -> AgentEventResponse:
    return AgentEventResponse(
        event_id=event.event_id,
        run_id=event.run_id,
        parent_event_id=event.parent_event_id,
        sequence_no=event.sequence_no,
        event_type=event.event_type,
        name=event.name,
        input=dict(event.input_payload or {}),
        output=dict(event.output_payload or {}),
        metadata=dict(event.meta_payload or {}),
        latency_ms=float(event.latency_ms or 0.0),
        token_usage=dict(event.token_usage or {}),
        created_at=event.created_at,
        has_checkpoint=has_checkpoint,
    )


class AgentTraceRecorder:
    """Persist events and checkpoints for one run.

    ``emit`` receives the serialized event so the streaming endpoint can push it
    to the client while the loop is still running.
    """

    def __init__(
        self,
        db: AsyncSession,
        run: ResearchRun,
        request: TurnScopedRequest,
        *,
        emit: Callable[[dict[str, Any]], None] | None = None,
        enabled: bool = True,
    ) -> None:
        self.db = db
        self.run = run
        self.request = request
        self.emit = emit
        self.enabled = enabled
        self.sequence_no = 0
        self.last_event_id: str | None = None
        self._checkpointed_events: set[str] = set()

    async def start(self) -> None:
        """Continue numbering after any events already written for this run."""

        if not self.enabled:
            return
        try:
            current = await self.db.scalar(
                select(func.max(AgentEvent.sequence_no)).where(AgentEvent.run_id == self.run.id)
            )
            self.sequence_no = int(current or 0)
            last = await self.db.scalar(
                select(AgentEvent.event_id)
                .where(AgentEvent.run_id == self.run.id)
                .order_by(AgentEvent.sequence_no.desc())
                .limit(1)
            )
            self.last_event_id = last
        except Exception as exc:  # noqa: BLE001 - tracing must not break the run
            logger.warning("agent_trace_start_failed run=%s error=%s", self.run.id, exc)
            self.enabled = False

    async def record(
        self,
        draft: TraceEventDraft,
        *,
        checkpoint: dict[str, Any] | None = None,
    ) -> AgentEvent | None:
        if not self.enabled:
            return None
        try:
            self.sequence_no += 1
            parent_event_id = draft.parent_event_id or self.last_event_id
            event = AgentEvent(
                event_id=make_id("evt"),
                run_id=self.run.id,
                parent_event_id=parent_event_id,
                sequence_no=self.sequence_no,
                event_type=draft.event_type,
                name=draft.name[:160],
                input_payload=redact(draft.input),
                output_payload=redact(draft.output),
                meta_payload=redact(draft.metadata),
                latency_ms=float(draft.latency_ms or 0.0),
                token_usage=redact(draft.token_usage),
            )
            self.db.add(event)
            if checkpoint is not None:
                self.db.add(
                    AgentCheckpoint(
                        checkpoint_id=make_id("ckpt"),
                        run_id=self.run.id,
                        event_id=event.event_id,
                        state_snapshot=redact(checkpoint, truncate=False),
                    )
                )
                self._checkpointed_events.add(event.event_id)
            await self.db.commit()
            self.last_event_id = event.event_id
        except Exception as exc:  # noqa: BLE001 - tracing must not break the run
            logger.warning("agent_trace_write_failed run=%s error=%s", self.run.id, exc)
            try:
                await self.db.rollback()
            except Exception:  # noqa: BLE001
                pass
            self.enabled = False
            return None

        if self.emit is not None:
            try:
                self.emit(event_to_response(event, has_checkpoint=checkpoint is not None).model_dump(mode="json"))
            except Exception as exc:  # noqa: BLE001
                logger.warning("agent_trace_emit_failed run=%s error=%s", self.run.id, exc)
        return event

    async def save_checkpoint(self, event: AgentEvent | None, snapshot: dict[str, Any]) -> None:
        """Attach a checkpoint to an event recorded earlier in this run."""

        if not self.enabled or event is None:
            return
        try:
            self.db.add(
                AgentCheckpoint(
                    checkpoint_id=make_id("ckpt"),
                    run_id=self.run.id,
                    event_id=event.event_id,
                    state_snapshot=redact(snapshot, truncate=False),
                )
            )
            await self.db.commit()
            self._checkpointed_events.add(event.event_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("agent_checkpoint_failed run=%s error=%s", self.run.id, exc)
            try:
                await self.db.rollback()
            except Exception:  # noqa: BLE001
                pass

    def has_checkpoint(self, event_id: str) -> bool:
        return event_id in self._checkpointed_events


def build_checkpoint_snapshot(
    *,
    request: TurnScopedRequest,
    messages: list[dict[str, Any]],
    history: list[dict[str, object]],
    evidence_items: list[EvidenceItem],
    trace: list[PlanExecutionStep],
    step_number: int,
    plan: PlanTasksResponse | None = None,
    final_text: str = "",
    context: BuildContextResponse | None = None,
    source_run_id: str | None = None,
    source_event_id: str | None = None,
) -> dict[str, Any]:
    """Snapshot exactly the state that drives the next loop iteration."""

    return {
        "version": 1,
        "request": {
            "project_id": request.project_id,
            "session_id": request.session_id,
            "sequence_id": request.sequence_id,
            "user_query": request.user_query,
            "asset_ids": list(request.asset_ids),
            "todo_id": request.todo_id,
        },
        "context": context.model_dump() if context is not None else None,
        "messages": list(messages),
        "history": list(history),
        "evidence_items": [item.model_dump() for item in evidence_items],
        "trace": [step.model_dump() for step in trace],
        "step_number": step_number,
        "plan": plan.model_dump() if plan is not None else None,
        "final_text": final_text,
        "source_run_id": source_run_id,
        "source_event_id": source_event_id,
    }


def resume_state_from_snapshot(snapshot: dict[str, Any]) -> AgentResumeState:
    """Rebuild loop state from a stored checkpoint snapshot."""

    plan_payload = snapshot.get("plan")
    context_payload = snapshot.get("context")
    return AgentResumeState(
        messages=[dict(item) for item in snapshot.get("messages") or []],
        history=[dict(item) for item in snapshot.get("history") or []],
        evidence_items=[
            EvidenceItem.model_validate(item) for item in snapshot.get("evidence_items") or []
        ],
        trace=[PlanExecutionStep.model_validate(item) for item in snapshot.get("trace") or []],
        step_number=int(snapshot.get("step_number") or 0),
        plan=PlanTasksResponse.model_validate(plan_payload) if plan_payload else None,
        final_text=str(snapshot.get("final_text") or ""),
        request=dict(snapshot.get("request") or {}),
        context=BuildContextResponse.model_validate(context_payload) if context_payload else None,
    )

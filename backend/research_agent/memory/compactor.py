"""Short-term memory compaction: recent raw messages + rolling summary + pinned state.

Scope: this module compresses *short-term* context only. It never extracts,
classifies, de-duplicates or stores long-term memory -- no episodic rows, no
semantic facts, no vector upserts. ``memory.consolidator`` keeps that job and the
two flows share nothing but the database session.

Trigger (model-capacity aware, never a fixed working-memory threshold)::

    MODEL_CONTEXT_LIMIT   -- resolved from the active model name
    COMPACTION_BUFFER     -- settings.short_term_compaction_buffer (default 13000)
    COMPACTION_TRIGGER    = MODEL_CONTEXT_LIMIT - COMPACTION_BUFFER

    current_context_tokens <  COMPACTION_TRIGGER -> run normally
    current_context_tokens >= COMPACTION_TRIGGER -> compact first

Compaction works oldest-first and never touches the most recent messages. Older
messages are folded into a structured rolling summary; high-priority task state
(goal, user requirements, decisions, constraints, open items, errors, stage) is
merged into an independently maintained pinned state, then completeness-checked
against the previous pinned state before anything is deleted.

Safety:
* source messages are deleted only after the new summary + pinned state are
  committed;
* a failed or malformed LLM response never deletes messages;
* the same batch is never compacted twice (the persisted cursor advances).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import httpx

from backend.research_agent.config import settings
from backend.research_agent.memory.short_term import (
    PinnedState,
    RollingSummary,
    compose_messages,
    dedupe_entries,
    lighten_message,
    message_token_estimate,
    messages_token_count,
    normalize_entry,
    parse_compaction_payload,
    seed_pinned_from_query,
    trim_summary,
    merge_pinned_state,
    merge_rolling_summary,
    missing_pinned_entries,
)

logger = logging.getLogger("uvicorn.error")

COMPACTION_BUFFER = 13000

# Model context capacities. Longest matching key wins, so a specific name can
# override a family. Override or extend with SHORT_TERM_MODEL_LIMITS (JSON).
KNOWN_MODEL_CONTEXT_LIMITS: dict[str, int] = {
    "deepseek-chat": 128_000,
    "deepseek-reasoner": 128_000,
    "deepseek": 128_000,
    "gpt-4.1": 1_047_576,
    "gpt-4o": 128_000,
    "gpt-4-turbo": 128_000,
    "o3": 200_000,
    "o4-mini": 200_000,
    "claude": 200_000,
    "qwen": 128_000,
    "glm-4": 128_000,
    "llama-3": 128_000,
}
DEFAULT_MODEL_CONTEXT_LIMIT = 128_000


# --- trigger arithmetic ---------------------------------------------------


def _configured_model_limits() -> dict[str, int]:
    raw = getattr(settings, "short_term_model_limits", "") or ""
    if isinstance(raw, Mapping):
        return {str(key).lower(): int(value) for key, value in raw.items()}
    try:
        parsed = json.loads(str(raw)) if raw else {}
    except (json.JSONDecodeError, TypeError):
        return {}
    if not isinstance(parsed, Mapping):
        return {}
    limits: dict[str, int] = {}
    for key, value in parsed.items():
        try:
            limits[str(key).lower()] = int(value)
        except (TypeError, ValueError):
            continue
    return limits


def resolve_model_context_limit(model: str | None = None) -> int:
    """Context capacity of the active model, in tokens."""

    explicit = int(getattr(settings, "short_term_model_context_limit", 0) or 0)
    if explicit > 0:
        return explicit

    name = (model or settings.llm_model or "").strip().lower()
    limits = {**KNOWN_MODEL_CONTEXT_LIMITS, **_configured_model_limits()}
    if name:
        matches = [key for key in limits if key and key in name]
        if matches:
            return int(limits[max(matches, key=len)])
    return DEFAULT_MODEL_CONTEXT_LIMIT


def compaction_buffer() -> int:
    return max(0, int(getattr(settings, "short_term_compaction_buffer", COMPACTION_BUFFER)))


def compaction_trigger(model: str | None = None) -> int:
    """Token count at which a model context must be compacted."""

    limit = resolve_model_context_limit(model)
    trigger = limit - compaction_buffer()
    return max(1, trigger)


def should_compact(current_tokens: int, model: str | None = None) -> bool:
    return current_tokens >= compaction_trigger(model)


def summary_max_tokens() -> int:
    return max(100, int(getattr(settings, "short_term_summary_max_tokens", 1200)))


def pinned_max_tokens() -> int:
    return max(100, int(getattr(settings, "short_term_pinned_max_tokens", 1200)))


def recent_min_messages() -> int:
    return max(2, int(getattr(settings, "short_term_recent_min_messages", 6)))


def recent_token_budget() -> int:
    return max(200, int(getattr(settings, "short_term_recent_token_budget", 16000)))


# --- selection ------------------------------------------------------------

INTERNAL_KEY = "_st_seq"


def message_seq(message: Mapping[str, Any]) -> int | None:
    value = message.get(INTERNAL_KEY)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def align_cut(messages: Sequence[Mapping[str, Any]], cut: int) -> int:
    """Move a cut index so no tool result is separated from its tool call."""

    cut = max(0, min(cut, len(messages)))

    # Never start the kept block with orphaned tool results.
    while cut < len(messages) and messages[cut].get("role") == "tool":
        cut += 1

    # Never end the compressed block with a tool call whose results are kept.
    while cut > 0 and cut < len(messages) and messages[cut - 1].get("role") == "assistant":
        previous = messages[cut - 1]
        if previous.get("tool_calls"):
            cut += 1
        else:
            break
    return cut


def protected_prefix_len(messages: Sequence[Mapping[str, Any]]) -> int:
    """Leading system messages (prompt, skills, memory block) are never history."""

    index = 0
    while index < len(messages) and messages[index].get("role") == "system":
        index += 1
    return index


def select_recent_start(
    messages: Sequence[Mapping[str, Any]],
    *,
    budget: int | None = None,
    minimum: int | None = None,
) -> int:
    """Index where the verbatim recent block begins.

    Walk backwards accumulating tokens (not a fixed number of turns), always
    keeping at least ``minimum`` messages, and include the whole tail turn: the
    last user message and everything after it. The return value is never below
    the protected system prefix, so a caller slicing ``[:cut]`` as expired
    history can never drop the system prompt.
    """

    total = len(messages)
    if total == 0:
        return 0

    budget = recent_token_budget() if budget is None else budget
    minimum = recent_min_messages() if minimum is None else minimum

    protected = protected_prefix_len(messages)

    keep_from = total
    used = 0
    for index in range(total - 1, -1, -1):
        cost = message_token_estimate(messages[index])
        if used + cost > budget and (total - index) > minimum:
            break
        used += cost
        keep_from = index

    # Minimum completeness: never compress the last N messages.
    keep_from = min(keep_from, total - minimum)

    # Keep the current turn together.
    for index in range(total - 1, protected - 1, -1):
        if messages[index].get("role") == "user":
            keep_from = min(keep_from, index)
            break

    keep_from = max(keep_from, protected)
    return align_cut(messages, max(0, keep_from))


# --- LLM ----------------------------------------------------------------

COMPACTION_SYSTEM_PROMPT = (
    "你是 Research Agent 的短期上下文压缩器。"
    "你只压缩会话上下文，不做长期记忆抽取、不生成 episodic/semantic 记忆、不评价用户偏好。"
    "你只能返回一个 JSON 对象，不要 Markdown，不要解释。"
    "要求：1) 把待压缩历史归纳进结构化滚动摘要；2) 维护固定保留状态；"
    "3) 固定保留状态只做新增、合并、明确覆盖，或在有明确证据时把旧条目放进“失效条目”；"
    "4) 不要把大段工具输出、日志、搜索结果原文抄进摘要，只保留结论与引用。"
)


def compaction_user_prompt(payload: Mapping[str, Any]) -> str:
    return (
        "输出 JSON schema：\n"
        "{\n"
        '  "滚动摘要": {"重要事实": [], "已完成事项": [], "重要资源": [], "历史结论": []},\n'
        '  "固定保留状态": {\n'
        '    "当前任务目标": "",\n'
        '    "用户明确要求": [], "关键决策": [], "关键约束": [],\n'
        '    "未完成事项": [], "关键错误状态": [],\n'
        '    "当前执行阶段": ""\n'
        "  },\n"
        '  "失效条目": {"未完成事项": [], "关键决策": [], "关键约束": [], '
        '"关键错误状态": [], "用户明确要求": []}\n'
        "}\n\n"
        "规则：\n"
        "- 固定保留状态必须包含“固定保留状态（压缩前）”的全部仍然有效内容；\n"
        "- 只有被新消息明确推翻/完成/失效的条目才写进“失效条目”；\n"
        "- 已完成事项写入滚动摘要的“已完成事项”，并从“未完成事项”移除；\n"
        "- 工具结果只保留：路径/查询、关键结论、错误原因与最终状态。\n\n"
        "输入 JSON：\n"
        f"{json.dumps(payload, ensure_ascii=False, default=str)}"
    )


def extract_json_object(text: str) -> str:
    stripped = (text or "").strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("LLM response does not contain a JSON object")
    return stripped[start : end + 1]


def _post_chat(messages: list[dict[str, str]], *, max_tokens: int) -> dict[str, Any]:
    if settings.llm_provider != "deepseek" or not settings.llm_api_key:
        raise RuntimeError("short-term compaction LLM is not configured")
    response = httpx.post(
        f"{settings.llm_api_base.rstrip('/')}/chat/completions",
        headers={
            "Authorization": f"Bearer {settings.llm_api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": settings.llm_model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": max_tokens,
        },
        timeout=60.0,
    )
    response.raise_for_status()
    content = str(response.json()["choices"][0]["message"]["content"]).strip()
    data = json.loads(extract_json_object(content))
    if not isinstance(data, dict):
        raise ValueError("compaction response must be a JSON object")
    return data


def llm_compact_short_term(payload: dict[str, Any]) -> dict[str, Any]:
    """One LLM call that updates summary + pinned state. Patchable in tests."""

    return _post_chat(
        [
            {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
            {"role": "user", "content": compaction_user_prompt(payload)},
        ],
        max_tokens=summary_max_tokens() + 600,
    )


def llm_resummarize_rolling_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Re-compress an oversized rolling summary; pinned state is not involved."""

    return _post_chat(
        [
            {
                "role": "system",
                "content": (
                    "你是短期上下文压缩器。只压缩“滚动摘要”，不要输出固定保留状态。"
                    "优先保留重要事实、已完成事项、重要资源、历史结论；"
                    "删除重复解释、中间讨论、可重新读取的信息。只返回 JSON 对象。"
                ),
            },
            {
                "role": "user",
                "content": (
                    '输出 JSON schema：{"滚动摘要": {"重要事实": [], "已完成事项": [], '
                    '"重要资源": [], "历史结论": []}}\n\n'
                    f"输入 JSON：\n{json.dumps(payload, ensure_ascii=False, default=str)}"
                ),
            },
        ],
        max_tokens=summary_max_tokens(),
    )


def compaction_llm_available() -> bool:
    return settings.llm_provider == "deepseek" and bool(settings.llm_api_key)


def expired_messages_payload(messages: Sequence[Mapping[str, Any]], limit: int = 40) -> list[dict[str, Any]]:
    """Lightened, truncated view of the messages about to be compressed."""

    payload: list[dict[str, Any]] = []
    for message in list(messages)[-limit:]:
        lightened = lighten_message(message)
        payload.append(
            {
                "role": lightened.get("role"),
                "content": str(lightened.get("content") or "")[:2000],
                "tool_calls": lightened.get("tool_calls"),
            }
        )
    return payload


@dataclass
class CompactionResult:
    triggered: bool = False
    applied: bool = False
    degraded: bool = False
    messages: list[dict[str, Any]] = field(default_factory=list)
    pinned: PinnedState = field(default_factory=PinnedState)
    summary: RollingSummary = field(default_factory=RollingSummary)
    compacted_count: int = 0
    compacted_tokens: int = 0
    context_tokens_before: int = 0
    context_tokens_after: int = 0
    trigger_tokens: int = 0
    error: str | None = None


class ShortTermCompactor:
    """Model-capacity aware compaction of one session's short-term context."""

    def __init__(
        self,
        *,
        session_id: str,
        project_id: str,
        model: str | None = None,
        store: Any | None = None,
        pinned: PinnedState | None = None,
        summary: RollingSummary | None = None,
        cursor: int = 0,
    ) -> None:
        self.session_id = session_id
        self.project_id = project_id
        self.model = model or settings.llm_model
        self.store = store
        self.pinned = pinned or PinnedState()
        self.summary = summary or RollingSummary()
        self.cursor = cursor

    # -- state ---------------------------------------------------------

    async def load_state(self) -> None:
        if self.store is None:
            return
        state = await self.store.get_state(self.session_id)
        if state is None:
            return
        self.pinned = PinnedState.from_payload(state.pinned_state)
        self.summary = RollingSummary.from_payload(state.rolling_summary)
        self.cursor = int(state.compacted_through_seq or 0)

    # -- inspection ----------------------------------------------------

    @property
    def trigger_tokens(self) -> int:
        return compaction_trigger(self.model)

    def context_tokens(self, messages: Sequence[Mapping[str, Any]]) -> int:
        return messages_token_count(messages)

    def needs_compaction(self, messages: Sequence[Mapping[str, Any]]) -> bool:
        if not getattr(settings, "short_term_compaction_enabled", True):
            return False
        return self.context_tokens(messages) >= self.trigger_tokens

    # -- ordering / composition ---------------------------------------

    def compose(self, messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """system -> pinned -> rolling summary -> recent raw -> current user.

        Internal ``_st_*`` keys are preserved; callers strip them at the model
        boundary.
        """

        return compose_messages(messages, self.pinned, self.summary)

    # -- main entry ----------------------------------------------------

    async def compact_if_needed(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        user_query: str = "",
        force: bool = False,
        max_rounds: int = 3,
    ) -> CompactionResult:
        before = list(messages)
        tokens_before = self.context_tokens(before)
        result = CompactionResult(
            messages=before,
            pinned=self.pinned,
            summary=self.summary,
            context_tokens_before=tokens_before,
            context_tokens_after=tokens_before,
            trigger_tokens=self.trigger_tokens,
        )
        if not force and not self.needs_compaction(before):
            return result
        result.triggered = True

        if user_query:
            self.pinned = seed_pinned_from_query(self.pinned, user_query)

        working = before
        rounds = 0
        applied_any = False
        while rounds < max_rounds and (force or self.context_tokens(working) >= self.trigger_tokens):
            rounds += 1
            cut = select_recent_start(working)
            if cut <= 0:
                break
            expired = list(working[:cut])
            result = await self._compact_batch(working, expired, result)
            applied_any = applied_any or result.applied
            if not result.applied:
                break
            if len(result.messages) >= len(working):
                # Guard against a batch that consumed nothing.
                break
            working = result.messages
            force = False

        result.messages = working
        result.pinned = self.pinned
        result.summary = self.summary
        result.applied = applied_any
        result.context_tokens_after = self.context_tokens(working)
        return result

    async def _compact_batch(
        self,
        messages: Sequence[Mapping[str, Any]],
        expired: Sequence[Mapping[str, Any]],
        result: CompactionResult,
    ) -> CompactionResult:
        if not expired:
            result.applied = False
            return result

        expired_tokens = self.context_tokens(expired)
        previous_pinned = self.pinned
        previous_summary = self.summary

        payload = {
            "session_id": self.session_id,
            "model": self.model,
            "触发线": self.trigger_tokens,
            "当前上下文令牌": self.context_tokens(messages),
            "固定保留状态（压缩前）": previous_pinned.to_payload(),
            "滚动摘要（压缩前）": previous_summary.to_payload(),
            "待压缩历史": expired_messages_payload(expired),
        }

        parsed = None
        if compaction_llm_available():
            try:
                raw = await asyncio.to_thread(llm_compact_short_term, payload)
            except Exception as exc:  # pragma: no cover - network path
                logger.warning(
                    "short_term_compaction_llm_failed session_id=%s error=%s",
                    self.session_id,
                    exc,
                )
                result.error = str(exc)
            else:
                parsed = parse_compaction_payload(raw)
                if not parsed.usable:
                    result.error = "invalid_compaction_payload"
                    parsed = None

        if parsed is None:
            # No usable model output: never delete source messages. The token
            # pressure is relieved only by lightening duplicated tool payloads.
            degraded = self._degrade(expired)
            if not degraded:
                result.applied = False
                return result
            self.pinned = previous_pinned
            self.summary = previous_summary
            remaining = [*degraded]
            result.messages = remaining + list(messages[len(expired):])
            result.degraded = True
            result.applied = True
            result.error = result.error or "compaction_degraded"
            return result

        new_summary = merge_rolling_summary(previous_summary, parsed.summary or previous_summary)
        if new_summary.token_estimate() > summary_max_tokens():
            new_summary = await self._resummarize(new_summary)

        candidate = merge_pinned_state(
            previous_pinned,
            parsed.pinned or previous_pinned,
            invalidated=parsed.invalidated,
            completed=new_summary.completed,
        )
        missing = missing_pinned_entries(
            previous_pinned,
            candidate,
            invalidated=parsed.invalidated,
            completed=new_summary.completed,
        )
        if missing:
            candidate = self._restore_missing(candidate, missing)

        self.pinned = self._enforce_pinned_budget(candidate)
        self.summary = new_summary

        # Persist first; only then are the source messages dropped.
        if self.store is not None:
            seqs = [message_seq(item) for item in expired if message_seq(item) is not None]
            try:
                await self.store.persist_compaction(
                    session_id=self.session_id,
                    project_id=self.project_id,
                    pinned=self.pinned,
                    summary=self.summary,
                    compacted_through_seq=max(seqs) if seqs else self.cursor,
                    meta={
                        "last_compacted_tokens": expired_tokens,
                        "context_tokens_before": result.context_tokens_before,
                        "trigger_tokens": self.trigger_tokens,
                    },
                )
            except Exception as exc:  # pragma: no cover - db safety net
                logger.warning(
                    "short_term_compaction_persist_failed session_id=%s error=%s",
                    self.session_id,
                    exc,
                )
                self.pinned = previous_pinned
                self.summary = previous_summary
                result.applied = False
                result.error = str(exc)
                return result
            self.cursor = max(seqs) if seqs else self.cursor

        kept = list(messages[len(expired):])
        result.messages = kept
        result.compacted_count += len(expired)
        result.compacted_tokens += expired_tokens
        result.applied = True
        return result

    def _degrade(self, expired: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Lighten temporary content so it stops crowding the context.

        Only entries whose lightened form actually shrinks are replaced; anything
        else is returned untouched. If nothing shrinks, the caller keeps the
        source messages exactly as they are.
        """

        degraded: list[dict[str, Any]] = []
        changed = False
        for message in expired:
            lightened = lighten_message(message)
            if messages_token_count([lightened]) < messages_token_count([message]):
                changed = True
                degraded.append(lightened)
            else:
                degraded.append(dict(message))
        return degraded if changed else []

    async def _resummarize(self, summary: RollingSummary) -> RollingSummary:
        if compaction_llm_available():
            try:
                raw = await asyncio.to_thread(
                    llm_resummarize_rolling_summary,
                    {"滚动摘要": summary.to_payload(), "最大令牌": summary_max_tokens()},
                )
            except Exception as exc:  # pragma: no cover - network path
                logger.warning(
                    "short_term_resummarize_failed session_id=%s error=%s",
                    self.session_id,
                    exc,
                )
            else:
                parsed = parse_compaction_payload(raw)
                if parsed.summary is not None:
                    compressed = merge_rolling_summary(RollingSummary(), parsed.summary)
                    if compressed.token_estimate() <= summary_max_tokens():
                        return compressed
                    return trim_summary(compressed, summary_max_tokens())
        return trim_summary(summary, summary_max_tokens())

    def _restore_missing(
        self,
        candidate: PinnedState,
        missing: Mapping[str, Sequence[str]],
    ) -> PinnedState:
        for name, entries in missing.items():
            if name in ("当前任务目标",):
                candidate.goal = candidate.goal or str(entries[0])
            elif name in ("当前执行阶段",):
                candidate.stage = candidate.stage or str(entries[0])
            else:
                current = candidate.list_field(name)
                candidate.set_list_field(
                    name,
                    dedupe_entries([*current, *[normalize_entry(item) for item in entries]]),
                )
        return candidate

    def _enforce_pinned_budget(self, state: PinnedState) -> PinnedState:
        from backend.research_agent.memory.short_term import enforce_pinned_budget

        return enforce_pinned_budget(state, pinned_max_tokens())

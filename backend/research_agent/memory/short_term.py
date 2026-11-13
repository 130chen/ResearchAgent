"""Structured short-term memory payloads and pure transforms.

This module is deliberately independent from long-term memory
(``consolidator``): nothing here reads or writes episodic / semantic memory and
nothing here calls an LLM. It only defines the data shapes and the deterministic
transforms that ``ShortTermCompactor`` orchestrates.

Three layers of short-term memory:

* recent raw messages  -- kept verbatim by the compactor;
* rolling summary      -- structured facts / completions / resources / conclusions;
* pinned state         -- task goal, user requirements, decisions, constraints,
                          open items, critical errors and execution stage.

Pinned state is *not* a summary: it is merged entry by entry, and old entries
are only dropped when the new batch contains explicit evidence that they are
invalid, superseded, or completed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from backend.research_agent.rag.ingestion.processing import token_count


# --- pinned state payload fields ------------------------------------------

PINNED_GOAL = "当前任务目标"
PINNED_REQUIREMENTS = "用户明确要求"
PINNED_DECISIONS = "关键决策"
PINNED_CONSTRAINTS = "关键约束"
PINNED_OPEN_ITEMS = "未完成事项"
PINNED_ERRORS = "关键错误状态"
PINNED_STAGE = "当前执行阶段"

PINNED_LIST_FIELDS: tuple[str, ...] = (
    PINNED_REQUIREMENTS,
    PINNED_DECISIONS,
    PINNED_CONSTRAINTS,
    PINNED_OPEN_ITEMS,
    PINNED_ERRORS,
)
PINNED_FIELDS: tuple[str, ...] = (PINNED_GOAL, *PINNED_LIST_FIELDS, PINNED_STAGE)

# --- rolling summary payload fields ---------------------------------------

SUMMARY_FACTS = "重要事实"
SUMMARY_COMPLETED = "已完成事项"
SUMMARY_RESOURCES = "重要资源"
SUMMARY_CONCLUSIONS = "历史结论"

SUMMARY_FIELDS: tuple[str, ...] = (
    SUMMARY_FACTS,
    SUMMARY_COMPLETED,
    SUMMARY_RESOURCES,
    SUMMARY_CONCLUSIONS,
)

# The LLM may name the entries its new state explicitly invalidates. Matching is
# textual: an old entry is dropped only when it matches one of these.
INVALIDATED_ENTRIES = "失效条目"

MAX_ENTRIES_PER_FIELD = 12
MAX_ENTRY_CHARS = 320
MAX_SUMMARY_ENTRIES_PER_FIELD = 10

_PUNCTUATION_RE = re.compile(r"[\s,，。.;；:：!?！？、\"'“”‘’()（）\[\]【】<>《》/\\|]+")


def normalize_entry(value: Any) -> str:
    """Return a compact single-line entry, or ``""`` for an unusable value."""

    if value is None:
        return ""
    if isinstance(value, Mapping):
        # Tolerate {text: ...} / {内容: ...} shaped entries from a model.
        for key in ("text", "content", "条目", "内容", "value"):
            if key in value:
                return normalize_entry(value.get(key))
        return normalize_entry(json.dumps(dict(value), ensure_ascii=False))
    if isinstance(value, (list, tuple, set)):
        return "；".join(part for part in (normalize_entry(item) for item in value) if part)
    text = " ".join(str(value).split())
    return text[:MAX_ENTRY_CHARS].strip()


def entry_key(value: str) -> str:
    """Normalized identity used for de-duplication and invalidation matching."""

    return _PUNCTUATION_RE.sub("", (value or "").lower())


def entries_match(left: str, right: str) -> bool:
    left_key = entry_key(left)
    right_key = entry_key(right)
    if not left_key or not right_key:
        return False
    return left_key == right_key or left_key in right_key or right_key in left_key


def dedupe_entries(entries: Iterable[str]) -> list[str]:
    kept: list[str] = []
    keys: list[str] = []
    for entry in entries:
        text = normalize_entry(entry)
        if not text:
            continue
        key = entry_key(text)
        if any(entries_match(text, existing) for existing in kept):
            continue
        kept.append(text)
        keys.append(key)
    return kept


def _normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple, set)):
        return []
    return dedupe_entries(normalize_entry(item) for item in value)


@dataclass
class PinnedState:
    """High-priority task state kept independently from the rolling summary."""

    goal: str = ""
    requirements: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    open_items: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stage: str = ""

    # -- serialization ----------------------------------------------------

    def to_payload(self) -> dict[str, Any]:
        return {
            PINNED_GOAL: self.goal,
            PINNED_REQUIREMENTS: list(self.requirements),
            PINNED_DECISIONS: list(self.decisions),
            PINNED_CONSTRAINTS: list(self.constraints),
            PINNED_OPEN_ITEMS: list(self.open_items),
            PINNED_ERRORS: list(self.errors),
            PINNED_STAGE: self.stage,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any] | None) -> "PinnedState":
        if not isinstance(payload, Mapping):
            return cls()
        return cls(
            goal=normalize_entry(payload.get(PINNED_GOAL)),
            requirements=_normalize_string_list(payload.get(PINNED_REQUIREMENTS)),
            decisions=_normalize_string_list(payload.get(PINNED_DECISIONS)),
            constraints=_normalize_string_list(payload.get(PINNED_CONSTRAINTS)),
            open_items=_normalize_string_list(payload.get(PINNED_OPEN_ITEMS)),
            errors=_normalize_string_list(payload.get(PINNED_ERRORS)),
            stage=normalize_entry(payload.get(PINNED_STAGE)),
        )

    # -- inspection -------------------------------------------------------

    def list_field(self, name: str) -> list[str]:
        return {
            PINNED_REQUIREMENTS: self.requirements,
            PINNED_DECISIONS: self.decisions,
            PINNED_CONSTRAINTS: self.constraints,
            PINNED_OPEN_ITEMS: self.open_items,
            PINNED_ERRORS: self.errors,
        }[name]

    def set_list_field(self, name: str, values: list[str]) -> None:
        if name == PINNED_REQUIREMENTS:
            self.requirements = values
        elif name == PINNED_DECISIONS:
            self.decisions = values
        elif name == PINNED_CONSTRAINTS:
            self.constraints = values
        elif name == PINNED_OPEN_ITEMS:
            self.open_items = values
        elif name == PINNED_ERRORS:
            self.errors = values

    def is_empty(self) -> bool:
        return not (
            self.goal
            or self.stage
            or any(self.list_field(name) for name in PINNED_LIST_FIELDS)
        )

    def token_estimate(self) -> int:
        if self.is_empty():
            return 0
        return token_count(self.render())

    def render(self) -> str:
        """Markdown-ish block handed to the model; pinned outranks the summary."""

        lines: list[str] = ["## 固定保留状态"]
        if self.goal:
            lines.append(f"- {PINNED_GOAL}: {self.goal}")
        if self.stage:
            lines.append(f"- {PINNED_STAGE}: {self.stage}")
        for name in PINNED_LIST_FIELDS:
            entries = self.list_field(name)
            if not entries:
                continue
            lines.append(f"- {name}:")
            lines.extend(f"  - {entry}" for entry in entries)
        return "\n".join(lines)


@dataclass
class RollingSummary:
    """Structured compression of history that is no longer kept verbatim."""

    facts: list[str] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    resources: list[str] = field(default_factory=list)
    conclusions: list[str] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        return {
            SUMMARY_FACTS: list(self.facts),
            SUMMARY_COMPLETED: list(self.completed),
            SUMMARY_RESOURCES: list(self.resources),
            SUMMARY_CONCLUSIONS: list(self.conclusions),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any] | None) -> "RollingSummary":
        if not isinstance(payload, Mapping):
            return cls()
        return cls(
            facts=_normalize_string_list(payload.get(SUMMARY_FACTS)),
            completed=_normalize_string_list(payload.get(SUMMARY_COMPLETED)),
            resources=_normalize_string_list(payload.get(SUMMARY_RESOURCES)),
            conclusions=_normalize_string_list(payload.get(SUMMARY_CONCLUSIONS)),
        )

    def list_field(self, name: str) -> list[str]:
        return {
            SUMMARY_FACTS: self.facts,
            SUMMARY_COMPLETED: self.completed,
            SUMMARY_RESOURCES: self.resources,
            SUMMARY_CONCLUSIONS: self.conclusions,
        }[name]

    def set_list_field(self, name: str, values: list[str]) -> None:
        if name == SUMMARY_FACTS:
            self.facts = values
        elif name == SUMMARY_COMPLETED:
            self.completed = values
        elif name == SUMMARY_RESOURCES:
            self.resources = values
        elif name == SUMMARY_CONCLUSIONS:
            self.conclusions = values

    def is_empty(self) -> bool:
        return not any(self.list_field(name) for name in SUMMARY_FIELDS)

    def token_estimate(self) -> int:
        if self.is_empty():
            return 0
        return token_count(self.render())

    def render(self) -> str:
        if self.is_empty():
            return ""
        lines: list[str] = ["## 结构化滚动摘要"]
        for name in SUMMARY_FIELDS:
            entries = self.list_field(name)
            if not entries:
                continue
            lines.append(f"- {name}:")
            lines.extend(f"  - {entry}" for entry in entries)
        return "\n".join(lines)


# --- merge / completeness -------------------------------------------------

MAX_PINNED_TOKEN_BUDGET = 1200


def _matches_any(entry: str, pool: Iterable[str]) -> bool:
    return any(entries_match(entry, candidate) for candidate in pool)


def dedupe_against(entries: Iterable[str], pool: Iterable[str]) -> list[str]:
    pool_list = [item for item in pool if item]
    kept: list[str] = []
    for entry in entries:
        text = normalize_entry(entry)
        if not text or _matches_any(text, pool_list) or _matches_any(text, kept):
            continue
        kept.append(text)
    return kept


def merge_pinned_state(
    previous: PinnedState,
    proposed: PinnedState,
    *,
    invalidated: Mapping[str, Sequence[str]] | None = None,
    completed: Sequence[str] = (),
) -> PinnedState:
    """Merge the model's proposed state into the previous one.

    Rules:
    * scalar fields (goal / stage) are overwritten only by a non-empty proposal;
    * every previous list entry is carried forward unless the proposal contains
      an explicit ``invalidated`` entry, or a completed entry supersedes it;
    * open items matched by a completed entry are removed.
    """

    invalidated = invalidated or {}
    completed_list = [normalize_entry(item) for item in completed if normalize_entry(item)]

    merged = PinnedState(
        goal=proposed.goal or previous.goal,
        stage=proposed.stage or previous.stage,
    )

    for name in PINNED_LIST_FIELDS:
        proposed_entries = dedupe_entries(proposed.list_field(name))
        invalid = [
            normalize_entry(item)
            for item in invalidated.get(name, ())
            if normalize_entry(item)
        ]
        proposed_entries = [
            entry
            for entry in proposed_entries
            if not _matches_any(entry, invalid)
        ]

        carried: list[str] = []
        for entry in previous.list_field(name):
            if _matches_any(entry, invalid):
                continue
            if name == PINNED_OPEN_ITEMS and _matches_any(entry, completed_list):
                continue
            if name == PINNED_ERRORS and _matches_any(entry, completed_list):
                continue
            if _matches_any(entry, proposed_entries):
                continue
            carried.append(entry)

        merged.set_list_field(name, dedupe_entries(proposed_entries + carried))

    return enforce_pinned_budget(merged)


def missing_pinned_entries(
    previous: PinnedState,
    current: PinnedState,
    *,
    invalidated: Mapping[str, Sequence[str]] | None = None,
    completed: Sequence[str] = (),
) -> dict[str, list[str]]:
    """Entries lost without evidence, per field. Used by the completeness check."""

    invalidated = invalidated or {}
    completed_list = [normalize_entry(item) for item in completed if normalize_entry(item)]
    missing: dict[str, list[str]] = {}

    if previous.goal and not current.goal:
        missing[PINNED_GOAL] = [previous.goal]
    if previous.stage and not current.stage:
        missing[PINNED_STAGE] = [previous.stage]

    for name in PINNED_LIST_FIELDS:
        invalid = [normalize_entry(item) for item in invalidated.get(name, ())]
        lost = []
        for entry in previous.list_field(name):
            if _matches_any(entry, current.list_field(name)):
                continue
            if _matches_any(entry, invalid):
                continue
            if name in (PINNED_OPEN_ITEMS, PINNED_ERRORS) and _matches_any(entry, completed_list):
                continue
            lost.append(entry)
        if lost:
            missing[name] = lost
    return missing


def enforce_pinned_budget(
    state: PinnedState,
    max_tokens: int = MAX_PINNED_TOKEN_BUDGET,
) -> PinnedState:
    """Bound pinned state without summarizing it.

    Trimming is deterministic and only ever drops the oldest entries of a field;
    gauging by token count keeps the block from crowding out recent messages.
    """

    state.goal = state.goal[:MAX_ENTRY_CHARS]
    state.stage = state.stage[:MAX_ENTRY_CHARS]
    for name in PINNED_LIST_FIELDS:
        entries = dedupe_entries(state.list_field(name))[:MAX_ENTRIES_PER_FIELD]
        state.set_list_field(name, entries)
    if state.token_estimate() <= max_tokens:
        return state

    # Shrink from the least critical fields first, oldest entry first.
    for name in (PINNED_ERRORS, PINNED_OPEN_ITEMS, PINNED_CONSTRAINTS, PINNED_DECISIONS, PINNED_REQUIREMENTS):
        entries = state.list_field(name)
        while entries and state.token_estimate() > max_tokens:
            entries = entries[1:]
            state.set_list_field(name, entries)
    if state.token_estimate() > max_tokens and state.goal:
        state.goal = state.goal[: max(40, len(state.goal) // 2)]
    if state.token_estimate() > max_tokens and state.stage:
        state.stage = state.stage[: max(20, len(state.stage) // 2)]
    return state


def merge_rolling_summary(
    previous: RollingSummary,
    proposed: RollingSummary,
    *,
    max_entries: int = MAX_SUMMARY_ENTRIES_PER_FIELD,
) -> RollingSummary:
    """Carry forward old summary entries, newest proposal first."""

    merged = RollingSummary()
    for name in SUMMARY_FIELDS:
        proposed_entries = dedupe_entries(proposed.list_field(name))
        carried = [
            entry
            for entry in previous.list_field(name)
            if not _matches_any(entry, proposed_entries)
        ]
        merged.set_list_field(name, (proposed_entries + carried)[:max_entries])
    return merged


def trim_summary(
    summary: RollingSummary,
    max_tokens: int,
    *,
    keep_per_field: int | None = None,
) -> RollingSummary:
    """Deterministic summary re-compression used when the LLM is unavailable.

    Priority: facts, completed work, resources, conclusions -- the same order the
    spec asks for -- dropping the oldest entries of the lowest-priority field
    first.
    """

    trimmed = RollingSummary(
        facts=list(summary.facts),
        completed=list(summary.completed),
        resources=list(summary.resources),
        conclusions=list(summary.conclusions),
    )
    if keep_per_field is not None:
        for name in SUMMARY_FIELDS:
            trimmed.set_list_field(name, trimmed.list_field(name)[:keep_per_field])
    if trimmed.token_estimate() <= max_tokens:
        return trimmed

    for name in (SUMMARY_CONCLUSIONS, SUMMARY_RESOURCES, SUMMARY_COMPLETED, SUMMARY_FACTS):
        entries = trimmed.list_field(name)
        while entries and trimmed.token_estimate() > max_tokens:
            entries = entries[1:]
            trimmed.set_list_field(name, entries)
    if trimmed.token_estimate() > max_tokens:
        for name in SUMMARY_FIELDS:
            entries = [entry[:120] for entry in trimmed.list_field(name)]
            trimmed.set_list_field(name, entries)
    return trimmed


# --- payload validation ---------------------------------------------------

@dataclass
class ParsedPayload:
    summary: RollingSummary | None = None
    pinned: PinnedState | None = None
    invalidated: dict[str, list[str]] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.summary is not None or self.pinned is not None


def _looks_like_summary(payload: Any) -> bool:
    return isinstance(payload, Mapping) and any(
        isinstance(payload.get(name), (list, tuple)) for name in SUMMARY_FIELDS
    )


def _looks_like_pinned(payload: Any) -> bool:
    if not isinstance(payload, Mapping):
        return False
    return bool(
        normalize_entry(payload.get(PINNED_GOAL))
        or normalize_entry(payload.get(PINNED_STAGE))
        or any(isinstance(payload.get(name), (list, tuple)) for name in PINNED_LIST_FIELDS)
    )


def parse_compaction_payload(payload: Any) -> ParsedPayload:
    """Validate a model response into summary / pinned / invalidated parts.

    Any structural problem yields a partial result: a valid half is kept, the
    invalid half is reported as ``None`` so the caller can carry the old value
    forward. A response with neither half is rejected.
    """

    if not isinstance(payload, Mapping):
        return ParsedPayload()

    summary_raw = payload.get("滚动摘要") or payload.get("summary")
    pinned_raw = payload.get("固定保留状态") or payload.get("pinned_state") or payload.get("pinned")
    invalidated_raw = (
        payload.get(INVALIDATED_ENTRIES)
        or payload.get("invalidated")
        or {}
    )

    parsed = ParsedPayload()
    if _looks_like_summary(summary_raw):
        parsed.summary = RollingSummary.from_payload(summary_raw)
    if _looks_like_pinned(pinned_raw):
        parsed.pinned = PinnedState.from_payload(pinned_raw)
    if isinstance(invalidated_raw, Mapping):
        for name in PINNED_LIST_FIELDS:
            values = _normalize_string_list(invalidated_raw.get(name))
            if values:
                parsed.invalidated[name] = values
    return parsed


# --- requirement seeding --------------------------------------------------

REQUIREMENT_CUES = (
    "必须",
    "务必",
    "不要",
    "不能",
    "禁止",
    "只改",
    "只修改",
    "只需",
    "只能",
    "不得",
    "必须不",
    "一定",
)


def seed_pinned_from_query(state: PinnedState, query: str) -> PinnedState:
    """Conservatively seed pinned state from one user query.

    Only sentences carrying a hard requirement cue become ``用户明确要求``
    entries. This runs without an LLM, so an explicit constraint survives even
    when every summary call fails.
    """

    text = " ".join((query or "").split())
    if not text:
        return state
    if not state.goal:
        state.goal = text[:MAX_ENTRY_CHARS]

    for piece in re.split(r"(?<=[。！？!?；;\n])", text):
        sentence = piece.strip(" \t\r\n")
        if not sentence or not any(cue in sentence for cue in REQUIREMENT_CUES):
            continue
        sentence = normalize_entry(sentence)
        if not sentence:
            continue
        if _matches_any(sentence, state.requirements):
            continue
        state.requirements = dedupe_entries([*state.requirements, sentence])[-MAX_ENTRIES_PER_FIELD:]
    return enforce_pinned_budget(state)


# --- message helpers ------------------------------------------------------

BLOCK_MARKER = "<!-- short-term-memory -->"

MESSAGE_RENDER_OVERHEAD = 4
MAX_LIGHTENED_TEXT_CHARS = 1200
ERROR_LINE_CUES = (
    "error",
    "exception",
    "traceback",
    "failed",
    "failure",
    "fatal",
    "错误",
    "异常",
    "失败",
    "报错",
)


def is_short_term_block(message: Mapping[str, Any]) -> bool:
    return str(message.get("content") or "").startswith(BLOCK_MARKER)


def render_short_term_block(pinned: PinnedState, summary: RollingSummary) -> str:
    """One system block; pinned state is always rendered above the summary."""

    parts = [BLOCK_MARKER]
    pinned_text = pinned.render()
    if pinned_text:
        parts.append(pinned_text)
    summary_text = summary.render()
    if summary_text:
        parts.append(summary_text)
    return "\n\n".join(parts)


def message_token_estimate(message: Mapping[str, Any]) -> int:
    total = MESSAGE_RENDER_OVERHEAD
    content = message.get("content")
    if isinstance(content, str):
        total += token_count(content)
    tool_calls = message.get("tool_calls")
    if tool_calls:
        total += token_count(json.dumps(tool_calls, ensure_ascii=False, default=str))
    return max(1, total)


def messages_token_count(messages: Sequence[Mapping[str, Any]]) -> int:
    return sum(message_token_estimate(message) for message in messages)


def strip_short_term_blocks(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(message) for message in messages if not is_short_term_block(message)]


def strip_internal_keys(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Drop ``_st_*`` bookkeeping keys at the model boundary."""

    return [
        {key: value for key, value in message.items() if not str(key).startswith("_st_")}
        for message in messages
    ]


def compose_messages(
    messages: Sequence[Mapping[str, Any]],
    pinned: PinnedState,
    summary: RollingSummary,
) -> list[dict[str, Any]]:
    """Order: system -> pinned -> summary -> recent raw -> current user.

    Any block from a previous composition is removed first, so repeated
    compaction cannot stack duplicate summaries.
    """

    body = strip_short_term_blocks(messages)
    system_index = 0
    while system_index < len(body) and body[system_index].get("role") == "system":
        system_index += 1

    block = render_short_term_block(pinned, summary)
    if not pinned.is_empty() or not summary.is_empty():
        # After the leading system prompt(s), before recent raw messages.
        body.insert(system_index, {"role": "system", "content": block})
    return body


def _short_tool_line(text: str, limit: int = 200) -> str:
    return " ".join(text.split())[:limit]


def _select_log_lines(lines: Sequence[str], limit: int = 8) -> list[str]:
    selected: list[str] = []
    for line in lines:
        lowered = line.lower()
        if any(cue in lowered for cue in ERROR_LINE_CUES):
            cleaned = _short_tool_line(line)
            if cleaned and cleaned not in selected:
                selected.append(cleaned)
        if len(selected) >= limit:
            break
    return selected


def _lighten_text(text: str, limit: int = MAX_LIGHTENED_TEXT_CHARS) -> str:
    collapsed = text.strip()
    if len(collapsed) <= limit:
        return collapsed
    head = collapsed[: limit // 2]
    tail = collapsed[-limit // 4 :]
    omitted = len(collapsed) - len(head) - len(tail)
    return f"{head}\n…[已省略 {omitted} 字符]…\n{tail}"


def lighten_tool_content(content: str, *, tool_name: str = "") -> str:
    """Deterministic, tool-aware lightening of one tool result.

    File reads keep their path/first lines and any code declarations; logs keep
    the error lines; search results keep the adopted-looking entries. The point
    is to stop large raw payloads from entering the rolling summary or the
    context a second time.
    """

    raw = content or ""
    parsed: Any = None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        parsed = None

    if isinstance(parsed, Mapping):
        ok = parsed.get("ok")
        summary = str(parsed.get("summary") or "").strip()
        body = parsed.get("output")
        error = parsed.get("error")
        parts = [f"ok={ok}"]
        if summary:
            parts.append(f"summary={_short_tool_line(summary, 240)}")
        if error is not None:
            parts.append(f"error={_lighten_text(json.dumps(error, ensure_ascii=False, default=str), 400)}")
        if isinstance(body, str) and body.strip():
            parts.append(f"output:\n{lighten_tool_output(body, tool_name=tool_name)}")
        return "\n".join(parts)

    return lighten_tool_output(raw, tool_name=tool_name)


def lighten_tool_output(content: str, *, tool_name: str = "") -> str:
    lines = [line.rstrip() for line in (content or "").splitlines() if line.strip()]
    if not lines:
        return ""
    if len(lines) <= 6 and len(content) <= MAX_LIGHTENED_TEXT_CHARS // 3:
        return "\n".join(lines)

    log_lines = _select_log_lines(lines)
    if log_lines:
        return (
            f"[log {len(lines)} 行，保留 {len(log_lines)} 条关键错误行]\n"
            + "\n".join(log_lines)
        )

    # Pure normal output (heartbeats, 200s, "ok"): drop the repetition entirely
    # and keep only counts plus the first/last line for inspection.
    declaration_lines = [line for line in lines if _is_declaration_line(line)]
    if not declaration_lines and _is_repetitive(lines):
        sample = _short_tool_line(lines[0], 120)
        # A single repeated line is the whole content; keep only its count and a
        # digest, never the line itself.
        return (
            f"[{tool_name or 'tool'} {len(lines)} 行重复正常输出已省略；"
            f"首行摘要 {len(sample)} 字符]"
        )

    kept = lines[:3] + lines[-2:]
    declarations = [_short_tool_line(line) for line in declaration_lines[:8]]
    parts = [_short_tool_line(line) for line in kept]
    parts.extend(item for item in declarations if item not in parts)
    body = "\n".join(parts)
    omitted = max(len(lines) - len(kept), 0)
    label = (
        f"{tool_name or 'tool'} {len(lines)} 行已轻量化"
        if not tool_name
        else f"{tool_name} 读取 {len(lines)} 行"
    )
    return f"[{label}，省略约 {omitted} 行]\n{body}"


def _is_declaration_line(line: str) -> bool:
    stripped = line.lstrip()
    return (
        stripped.startswith(("class ", "def ", "async def ", "import ", "from "))
        or bool(re.match(r"^[\w.-]+\s*[:=]", stripped))
        or bool(re.match(r"^[\w.-]+\s*[:=]", line))
    )


def _is_repetitive(lines: Sequence[str]) -> bool:
    normalized = {_short_tool_line(line, 120) for line in lines}
    if len(lines) < 12:
        return False
    return len(normalized) <= max(2, len(lines) // 10)


def lighten_message(message: Mapping[str, Any]) -> dict[str, Any]:
    """Return a lighter copy of a compressible message."""

    lightened = dict(message)
    role = str(message.get("role") or "")

    if role == "tool":
        lightened["content"] = lighten_tool_content(str(message.get("content") or ""))
        return lightened

    if role == "assistant" and message.get("tool_calls"):
        calls = []
        for call in message.get("tool_calls") or []:
            function = (call or {}).get("function") or {}
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                arguments = _lighten_text(arguments, 120)
            calls.append(
                {
                    "id": call.get("id"),
                    "type": call.get("type", "function"),
                    "function": {
                        "name": function.get("name", ""),
                        "arguments": arguments,
                    },
                }
            )
        lightened["tool_calls"] = calls
        if isinstance(lightened.get("content"), str):
            lightened["content"] = _lighten_text(lightened["content"], 600)
        return lightened

    if isinstance(message.get("content"), str):
        lightened["content"] = _lighten_text(message["content"])
    return lightened

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, JSON, String, Text, UniqueConstraint
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.research_agent.context.db import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    title: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="active", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    sessions: Mapped[list["ChatSession"]] = relationship(back_populates="project", cascade="all, delete-orphan")
    todos: Mapped[list["Todo"]] = relationship(back_populates="project", cascade="all, delete-orphan")
    runs: Mapped[list["ResearchRun"]] = relationship(back_populates="project", cascade="all, delete-orphan")
    working_memories: Mapped[list["WorkingMemoryItem"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
    )
    episodic_memories: Mapped[list["EpisodicMemoryItem"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
    )
    semantic_memories: Mapped[list["SemanticMemoryFact"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
    )


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    title: Mapped[str] = mapped_column(String(160), default="新会话", nullable=False)
    summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="active", nullable=False)
    last_sequence_id: Mapped[int] = mapped_column(default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    project: Mapped[Project] = relationship(back_populates="sessions")
    runs: Mapped[list["ResearchRun"]] = relationship(back_populates="session", cascade="all, delete-orphan")


class Asset(Base):
    __tablename__ = "assets"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    title: Mapped[str] = mapped_column(String(120), nullable=False)
    asset_type: Mapped[str] = mapped_column(String(24), default="note", nullable=False)
    content: Mapped[str] = mapped_column(Text().with_variant(LONGTEXT(), "mysql"), default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )


class Todo(Base):
    __tablename__ = "todos"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="todo", nullable=False)
    priority: Mapped[str] = mapped_column(String(16), default="medium", nullable=False)
    last_run_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    project: Mapped[Project] = relationship(back_populates="todos")
    runs: Mapped[list["ResearchRun"]] = relationship(back_populates="todo")


class ResearchRun(Base):
    __tablename__ = "research_runs"
    __table_args__ = (UniqueConstraint("session_id", "sequence_id", name="uq_research_runs_session_sequence"),)

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    session_id: Mapped[str] = mapped_column(ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False)
    todo_id: Mapped[str | None] = mapped_column(ForeignKey("todos.id", ondelete="SET NULL"), nullable=True)
    # Branch lineage. A replay/fork run points back at the run it was restored
    # from, and at the exact event whose checkpoint supplied the state.
    parent_run_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    forked_from_event_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    origin: Mapped[str] = mapped_column(String(16), default="user", nullable=False)
    fork_instruction: Mapped[str] = mapped_column(Text, default="", nullable=False)
    sequence_id: Mapped[int] = mapped_column(nullable=False)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="completed", nullable=False)
    trace_id: Mapped[str] = mapped_column(String(48), nullable=False)
    answer_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    context_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    plan_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    retrieval_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    answer_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    memory_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    project: Mapped[Project] = relationship(back_populates="runs")
    session: Mapped[ChatSession] = relationship(back_populates="runs")
    todo: Mapped[Todo | None] = relationship(back_populates="runs")
    events: Mapped[list["AgentEvent"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="AgentEvent.sequence_no",
    )
    checkpoints: Mapped[list["AgentCheckpoint"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
    )


class AgentEvent(Base):
    """A single observable step inside one agent run."""

    __tablename__ = "agent_events"

    event_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("research_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    parent_event_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    sequence_no: Mapped[int] = mapped_column(nullable=False)
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)
    name: Mapped[str] = mapped_column(String(160), default="", nullable=False)
    # Payload columns are named *_payload because `metadata` is reserved by the
    # declarative base; the API exposes them as input / output / metadata.
    input_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    output_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    meta_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    token_usage: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    run: Mapped[ResearchRun] = relationship(back_populates="events")
    checkpoints: Mapped[list["AgentCheckpoint"]] = relationship(
        back_populates="event",
        cascade="all, delete-orphan",
    )


class AgentCheckpoint(Base):
    """Restorable snapshot of the agent state taken at a key event.

    ``state_snapshot`` holds the data that actually drives the next step of the
    loop (the model transcript, tool history, evidence, plan and step cursor),
    not a generic copy of the request.
    """

    __tablename__ = "agent_checkpoints"

    checkpoint_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("research_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    event_id: Mapped[str | None] = mapped_column(
        ForeignKey("agent_events.event_id", ondelete="CASCADE"), nullable=True, index=True
    )
    state_snapshot: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    run: Mapped[ResearchRun] = relationship(back_populates="checkpoints")
    event: Mapped[AgentEvent | None] = relationship(back_populates="checkpoints")


#保存会话内近期问答、短期上下文
class WorkingMemoryItem(Base):
    __tablename__ = "working_memory_items"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    session_id: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    sequence_id: Mapped[int] = mapped_column(default=0, nullable=False)
    memory_key: Mapped[str] = mapped_column(String(64), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    importance: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    source: Mapped[str] = mapped_column(String(32), default="runtime_api", nullable=False)
    meta_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    project: Mapped[Project] = relationship(back_populates="working_memories")

#保存项目级研究事件
class EpisodicMemoryItem(Base):
    __tablename__ = "episodic_memory_items"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    session_id: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    sequence_id: Mapped[int] = mapped_column(default=0, nullable=False)
    event_type: Mapped[str] = mapped_column(String(48), default="research_run", nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    importance: Mapped[float] = mapped_column(Float, default=0.7, nullable=False)
    source: Mapped[str] = mapped_column(String(32), default="runtime_api", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    project: Mapped[Project] = relationship(back_populates="episodic_memories")

#保存抽取后的事实、决策、开放问题、偏好
class SemanticMemoryFact(Base):
    __tablename__ = "semantic_memory_facts"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    session_id: Mapped[str | None] = mapped_column(String(48), nullable=True, index=True)
    sequence_id: Mapped[int] = mapped_column(default=0, nullable=False)
    fact_type: Mapped[str] = mapped_column(String(32), default="fact", nullable=False)
    memory_key: Mapped[str] = mapped_column(String(64), nullable=False)
    statement: Mapped[str] = mapped_column(Text, nullable=False)
    subject: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    predicate: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    object: Mapped[str] = mapped_column(String(240), default="", nullable=False)
    importance: Mapped[float] = mapped_column(Float, default=0.7, nullable=False)
    source: Mapped[str] = mapped_column(String(32), default="runtime_api", nullable=False)
    meta_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    project: Mapped[Project] = relationship(back_populates="semantic_memories")


# 会话级短期上下文：结构化滚动摘要 + 固定保留状态 + 压缩游标
#
# 与长时记忆（episodic / semantic）完全独立：这里只保存“已经压缩掉的历史语义”，
# 不参与长期记忆抽取，也不进向量库。
class SessionShortTermState(Base):
    __tablename__ = "session_short_term_states"

    session_id: Mapped[str] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="CASCADE"), primary_key=True
    )
    project_id: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    # 已经压缩过的最后一条消息游标；同一批消息不会被重复压缩。
    compacted_through_seq: Mapped[int] = mapped_column(default=0, nullable=False)
    # 滚动摘要的内容指纹与消息序号区间，用于幂等与审计。
    summary_source_version: Mapped[int] = mapped_column(default=0, nullable=False)
    pinned_state: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    rolling_summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    # 压缩元数据：压缩次数、最近一次触发时的令牌数等。
    meta_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    session: Mapped[ChatSession] = relationship(foreign_keys=[session_id])


# 会话原始消息（短期上下文）。压缩覆盖后会删除对应行；与 WorkingMemoryItem
# 不同，这里保存的是完整对话轮次（user / assistant / tool），而不是问答摘要。
class ShortTermMessage(Base):
    __tablename__ = "short_term_messages"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    seq: Mapped[int] = mapped_column(nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, default="", nullable=False)
    tool_call_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    meta_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    session: Mapped[ChatSession] = relationship(foreign_keys=[session_id])



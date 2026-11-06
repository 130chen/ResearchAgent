from __future__ import annotations

import ast
from io import BytesIO
import logging
import math
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterator

import httpx
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.research_agent.rag.ingestion.asset_ingest import parse_uploaded_asset
from backend.research_agent.config import settings
from backend.research_agent.context.db import SessionLocal
from backend.research_agent.context.db_models import Asset, ChatSession, Project, ResearchRun, Todo, WorkingMemoryItem
from backend.research_agent.retrievers.live_tools import LiveToolResult, LiveToolRoute, execute_live_tool, select_live_tool
from backend.research_agent.memory.manager import (
    build_memory_context_bundle,
    consolidate_layered_memories,
    consolidate_long_term_memories,
    list_layered_memories,
)
from backend.research_agent.context.models import (
    AnswerQualityReport,
    AnswerResponse,
    AssetCreate,
    AssetResponse,
    AssetUpdate,
    BuildContextResponse,
    ChatSessionCreate,
    ChatSessionResponse,
    ChatSessionUpdate,
    Citation,
    ConsolidateMemoryRequest,
    ConsolidateMemoryResponse,
    EvidenceItem,
    MemoryItem,
    MemoryRecordResponse,
    PlanExecutionStep,
    PlanTasksResponse,
    ProjectCreate,
    ProjectResponse,
    ProjectUpdate,
    QueryRewriteResponse,
    QueryRewriteVariant,
    ResumableUploadCompleteRequest,
    ResumableUploadInitRequest,
    ResumableUploadStatusResponse,
    ResearchRunDetailResponse,
    ResearchTask,
    RetrieveResponse,
    TodoCreate,
    TodoResponse,
    TodoUpdate,
    TurnScopedRequest,
)
from backend.research_agent.agent.schemas import (
    AgentDecision,
    AgentToolObservation,
    AgentToolSpec,
    ResearchSkillSpec,
)
from backend.research_agent.agent.tools import (
    agent_tool_catalog,
    agent_tool_catalog_payload,
    agent_tool_registry,
    list_agent_tools_payload,
    research_skill_registry,
    skill_tool_registry_payload,
)
from backend.research_agent.agent.planner import (
    agent_decision_from_payload,
    agent_history_text,
    choose_agent_next_step,
    extract_expression,
    extract_todo_title,
    fallback_agent_next_step,
    llm_agent_next_step,
    normalize_agent_action,
    summarize_agent_observations,
    wants_memory_write,
    wants_todo_creation,
    wants_todo_list,
)
from backend.research_agent.memory.semantic_store import get_semantic_memory_store
from backend.research_agent.rag.answering import (
    agent_should_use_direct_llm_fallback,
    answer_quality_level,
    assess_answer_quality,
    attach_answer_quality,
    citations_from_evidence,
    clamp_quality_score,
    contains_restrictive_fallback_text,
    direct_llm_answer,
    evidence_brief_text,
    fallback_agent_synthesize_answer,
    llm_agent_synthesize_answer,
    llm_available,
    llm_headers,
    synthesize_agent_answer,
    try_direct_llm_answer,
)
from backend.research_agent.rag.ingestion import build_chunks, chunk_payloads, sync_asset_chunks
from backend.research_agent.rag.pipeline import mark_tasks_completed, plan_text
from backend.research_agent.rag.query_rewrite import (
    add_query_rewrite_variant,
    build_query_rewrite,
    concept_overview_search_query,
    focused_memory_observation_text,
    has_any_term,
    hyde_document_query,
    infer_query_rewrite_intent,
    is_concept_overview_query,
    is_lookup_query,
    is_memory_intent_query,
    lexical_keyword_query,
    memory_line_score,
    memory_query_terms,
    normalize_standalone_query,
    planned_search_queries,
    query_rewrite_search_queries,
    query_rewrite_weight_map,
    quoted_title,
    semantic_communication_expansion,
    step_back_query,
)
from backend.research_agent.rag.retrieval import (
    centered_context,
    evidence_labels,
    expand_child_hit_context,
    hybrid_retrieve,
    merge_retrieval_hits,
    retrieval_strength,
    should_replan,
)
from backend.research_agent.rag.text import compact_text, dedupe_preserve_order, utc_now
from backend.research_agent.rag.vector_store import get_vector_store, tokenize


HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class ToolPlannerDecision:
    route: LiveToolRoute | None
    planner_mode: str
    reason: str
    fallback_reason: str = ""


@dataclass(frozen=True)
class PlanReactDecision:
    thought: str
    action: str
    server: str
    capability_type: str
    name: str
    arguments: dict[str, object]
    is_done: bool = False
    answer_fragment: str = ""


@dataclass
class PlanReactObservation:
    server: str
    capability_type: str
    name: str
    summary: str
    content: str
    metadata: dict[str, object]
    status: str = "completed"


def make_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"






def slugify(text: str) -> str:
    normalized = re.sub(r"[^\w\u4e00-\u9fff]+", "-", text.strip().lower())
    return normalized.strip("-")[:48] or "chunk"


def markdown_sections(text: str) -> list[tuple[str, str]]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    sections: list[tuple[str, str]] = []
    heading_stack: dict[int, str] = {}
    current_heading = "正文"
    current_lines: list[str] = []

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_heading, body))

    for raw_line in lines:
        stripped = raw_line.strip()
        match = HEADING_RE.match(stripped)
        if match:
            flush()
            current_lines = []
            level = len(match.group(1))
            heading_stack[level] = match.group(2).strip()
            for key in list(heading_stack):
                if key > level:
                    del heading_stack[key]
            current_heading = " / ".join(heading_stack[index] for index in sorted(heading_stack))
            continue
        current_lines.append(raw_line)
    flush()
    return sections or [("正文", text.strip())]


def project_to_response(db: Session, project: Project) -> ProjectResponse:
    return ProjectResponse(
        id=project.id,
        title=project.title,
        description=project.description,
        status=project.status,
        session_count=db.query(ChatSession).filter(ChatSession.project_id == project.id).count(),
        todo_count=db.query(Todo).filter(Todo.project_id == project.id).count(),
        run_count=db.query(ResearchRun).filter(ResearchRun.project_id == project.id).count(),
        created_at=project.created_at,
        updated_at=project.updated_at,
    )


def session_to_response(db: Session, session: ChatSession) -> ChatSessionResponse:
    return ChatSessionResponse(
        id=session.id,
        project_id=session.project_id,
        title=session.title,
        summary=session.summary,
        status=session.status,
        last_sequence_id=session.last_sequence_id,
        turn_count=db.query(ResearchRun).filter(ResearchRun.session_id == session.id).count(),
        created_at=session.created_at,
        updated_at=session.updated_at,
    )


def todo_to_response(todo: Todo) -> TodoResponse:
    return TodoResponse.model_validate(todo)


def asset_to_response(asset: Asset) -> AssetResponse:
    return AssetResponse.model_validate(asset)


def decode_text_content(raw: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Uploaded file must be a UTF-8 or GB18030 text file")


def uploaded_asset_title(filename: str, title: str | None = None) -> str:
    return (title or filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]).strip()


def touch_project(project: Project) -> None:
    project.updated_at = utc_now()


def touch_session(session: ChatSession) -> None:
    session.updated_at = utc_now()


def get_project(db: Session, project_id: str) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise ValueError("Project not found")
    return project


def get_chat_session(db: Session, project_id: str, session_id: str) -> ChatSession:
    session = db.scalar(select(ChatSession).where(ChatSession.id == session_id, ChatSession.project_id == project_id))
    if session is None:
        raise ValueError("Session not found in project")
    return session


def get_todo(db: Session, todo_id: str) -> Todo:
    todo = db.get(Todo, todo_id)
    if todo is None:
        raise ValueError("Todo not found")
    return todo


def get_project_todo(db: Session, project_id: str, todo_id: str) -> Todo:
    todo = db.scalar(select(Todo).where(Todo.id == todo_id, Todo.project_id == project_id))
    if todo is None:
        raise ValueError("Todo not found in project")
    return todo


def ensure_next_sequence(session: ChatSession, sequence_id: int) -> None:
    expected = session.last_sequence_id + 1
    if sequence_id != expected:
        raise ValueError(f"Sequence id must be {expected} for this session")


def list_projects(db: Session) -> list[ProjectResponse]:
    projects = db.scalars(select(Project).order_by(desc(Project.updated_at))).all()
    return [project_to_response(db, project) for project in projects]


def create_project(db: Session, payload: ProjectCreate) -> ProjectResponse:
    project = Project(
        id=make_id("proj"),
        title=payload.title,
        description=payload.description,
        status=payload.status,
    )
    db.add(project)
    db.commit()
    db.refresh(project)
    return project_to_response(db, project)


def update_project(db: Session, project_id: str, payload: ProjectUpdate) -> ProjectResponse:
    project = get_project(db, project_id)
    for key, value in payload.model_dump(exclude_none=True).items():
        setattr(project, key, value)
    db.commit()
    db.refresh(project)
    return project_to_response(db, project)


def delete_project(db: Session, project_id: str) -> None:
    project = get_project(db, project_id)
    get_semantic_memory_store().delete_project(project_id)
    db.delete(project)
    db.commit()


def list_sessions(db: Session, project_id: str) -> list[ChatSessionResponse]:
    get_project(db, project_id)
    sessions = db.scalars(
        select(ChatSession).where(ChatSession.project_id == project_id).order_by(desc(ChatSession.updated_at))
    ).all()
    return [session_to_response(db, session) for session in sessions]


def create_session(db: Session, project_id: str, payload: ChatSessionCreate) -> ChatSessionResponse:
    project = get_project(db, project_id)
    session = ChatSession(
        id=make_id("sess"),
        project_id=project_id,
        title=payload.title,
    )
    db.add(session)
    touch_project(project)
    db.commit()
    db.refresh(session)
    return session_to_response(db, session)


def update_session(db: Session, session_id: str, payload: ChatSessionUpdate) -> ChatSessionResponse:
    session = db.get(ChatSession, session_id)
    if session is None:
        raise ValueError("Session not found")
    for key, value in payload.model_dump(exclude_none=True).items():
        setattr(session, key, value)
    touch_project(get_project(db, session.project_id))
    db.commit()
    db.refresh(session)
    return session_to_response(db, session)


def delete_session(db: Session, project_id: str, session_id: str) -> None:
    session = get_chat_session(db, project_id, session_id)
    run_ids = [run.id for run in session.runs]
    if run_ids:
        todos = db.scalars(select(Todo).where(Todo.project_id == project_id, Todo.last_run_id.in_(run_ids))).all()
        for todo in todos:
            todo.last_run_id = None
    memories = db.scalars(
        select(WorkingMemoryItem).where(
            WorkingMemoryItem.project_id == project_id,
            WorkingMemoryItem.session_id == session_id,
        )
    ).all()
    for item in memories:
        db.delete(item)
    project = get_project(db, project_id)
    db.delete(session)
    touch_project(project)
    db.commit()


def list_assets(db: Session) -> list[AssetResponse]:
    assets = db.scalars(select(Asset).order_by(desc(Asset.updated_at))).all()
    return [asset_to_response(asset) for asset in assets]








def create_asset(db: Session, payload: AssetCreate) -> AssetResponse:
    asset = Asset(
        id=make_id("asset"),
        title=payload.title,
        asset_type=payload.asset_type,
        content=payload.content,
    )
    db.add(asset)
    db.flush()
    #分块，向量化，存入Qdrant数据库
    sync_asset_chunks([asset], [asset.id])
    db.commit()
    db.refresh(asset)
    return asset_to_response(asset)


def update_asset(db: Session, asset_id: str, payload: AssetUpdate) -> AssetResponse:
    asset = db.get(Asset, asset_id)
    if asset is None:
        raise ValueError("Asset not found")
    for key, value in payload.model_dump(exclude_none=True).items():
        setattr(asset, key, value)
    db.flush()
    get_vector_store().delete_asset(asset.id)
    sync_asset_chunks([asset], [asset.id])
    db.commit()
    db.refresh(asset)
    return asset_to_response(asset)


def delete_asset(db: Session, asset_id: str) -> None:
    asset = db.get(Asset, asset_id)
    if asset is None:
        raise ValueError("Asset not found")
    get_vector_store().delete_asset(asset.id)
    db.delete(asset)
    db.commit()


def normalize_file_md5(file_md5: str) -> str:
    normalized = file_md5.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{32}", normalized):
        raise ValueError("file_md5 must be a 32-character hexadecimal MD5")
    return normalized


def resumable_upload_meta_key(upload_id: str) -> str:
    return f"asset-upload:{upload_id}:meta"


def resumable_upload_bitmap_key(upload_id: str) -> str:
    return f"asset-upload:{upload_id}:chunks"


def safe_object_name(filename: str) -> str:
    basename = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].strip() or "upload"
    return re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]+", "_", basename)[:180] or "upload"


class RedisUploadProgressStore:
    def __init__(self) -> None:
        from redis import Redis

        self.client = Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            decode_responses=True,
        )

    def save_meta(self, upload_id: str, meta: dict[str, object]) -> None:
        payload = {key: str(value) for key, value in meta.items() if value is not None}
        self.client.hset(resumable_upload_meta_key(upload_id), mapping=payload)

    def get_meta(self, upload_id: str) -> dict[str, str]:
        return dict(self.client.hgetall(resumable_upload_meta_key(upload_id)))

    def mark_chunk_uploaded(self, upload_id: str, chunk_index: int) -> None:
        self.client.setbit(resumable_upload_bitmap_key(upload_id), chunk_index, 1)

    def uploaded_chunks(self, upload_id: str, total_chunks: int) -> list[int]:
        bitmap_key = resumable_upload_bitmap_key(upload_id)
        return [index for index in range(total_chunks) if int(self.client.getbit(bitmap_key, index))]


class MinioChunkStorage:
    def __init__(self) -> None:
        from minio import Minio

        self.client = Minio(
            f"{settings.minio_host}:{settings.minio_port}",
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
        )
        self.bucket = settings.minio_bucket_artifacts
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)

    def chunk_object_key(self, upload_id: str, chunk_index: int) -> str:
        return f"resumable-assets/{upload_id}/chunks/{chunk_index:08d}.part"

    def final_object_key(self, upload_id: str, filename: str) -> str:
        return f"resumable-assets/{upload_id}/final/{safe_object_name(filename)}"

    def put_chunk(self, upload_id: str, chunk_index: int, data: bytes, content_type: str) -> str:
        object_key = self.chunk_object_key(upload_id, chunk_index)
        self.client.put_object(
            self.bucket,
            object_key,
            BytesIO(data),
            length=len(data),
            content_type=content_type or "application/octet-stream",
        )
        return object_key

    def compose_chunks(self, upload_id: str, total_chunks: int, final_object_key: str) -> str:
        if total_chunks <= 0:
            raise ValueError("total_chunks must be positive")
        if total_chunks == 1:
            from minio.commonconfig import CopySource

            self.client.copy_object(
                self.bucket,
                final_object_key,
                CopySource(self.bucket, self.chunk_object_key(upload_id, 0)),
            )
            return final_object_key
        from minio.commonconfig import ComposeSource

        sources = [
            ComposeSource(self.bucket, self.chunk_object_key(upload_id, chunk_index))
            for chunk_index in range(total_chunks)
        ]
        self.client.compose_object(self.bucket, final_object_key, sources)
        return final_object_key

    def read_object(self, object_key: str) -> bytes:
        response = self.client.get_object(self.bucket, object_key)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()


class LocalUploadProgressStore:
    """Filesystem-backed upload progress store (no Redis required)."""

    def __init__(self) -> None:
        self.root = Path(settings.resumable_upload_local_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _upload_dir(self, upload_id: str) -> Path:
        return self.root / upload_id

    def _meta_path(self, upload_id: str) -> Path:
        return self._upload_dir(upload_id) / "meta.json"

    def _chunks_path(self, upload_id: str) -> Path:
        return self._upload_dir(upload_id) / "chunks.json"

    def save_meta(self, upload_id: str, meta: dict[str, object]) -> None:
        upload_dir = self._upload_dir(upload_id)
        upload_dir.mkdir(parents=True, exist_ok=True)
        current = self.get_meta(upload_id)
        current.update({key: str(value) for key, value in meta.items() if value is not None})
        self._meta_path(upload_id).write_text(
            json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def get_meta(self, upload_id: str) -> dict[str, str]:
        path = self._meta_path(upload_id)
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(key): str(value) for key, value in data.items()}

    def _uploaded_indexes(self, upload_id: str) -> list[int]:
        path = self._chunks_path(upload_id)
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(data, list):
            return []
        return sorted({int(item) for item in data if isinstance(item, int) or str(item).isdigit()})

    def mark_chunk_uploaded(self, upload_id: str, chunk_index: int) -> None:
        indexes = set(self._uploaded_indexes(upload_id))
        indexes.add(int(chunk_index))
        upload_dir = self._upload_dir(upload_id)
        upload_dir.mkdir(parents=True, exist_ok=True)
        self._chunks_path(upload_id).write_text(json.dumps(sorted(indexes)), encoding="utf-8")

    def uploaded_chunks(self, upload_id: str, total_chunks: int) -> list[int]:
        return [index for index in self._uploaded_indexes(upload_id) if 0 <= index < total_chunks]


class LocalChunkStorage:
    """Filesystem-backed chunk storage (no MinIO required)."""

    def __init__(self) -> None:
        self.root = Path(settings.resumable_upload_local_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, object_key: str) -> Path:
        return self.root / object_key

    def chunk_object_key(self, upload_id: str, chunk_index: int) -> str:
        return f"{upload_id}/chunks/{chunk_index:08d}.part"

    def final_object_key(self, upload_id: str, filename: str) -> str:
        return f"{upload_id}/final/{safe_object_name(filename)}"

    def put_chunk(self, upload_id: str, chunk_index: int, data: bytes, content_type: str) -> str:
        del content_type
        object_key = self.chunk_object_key(upload_id, chunk_index)
        path = self._path(object_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return object_key

    def compose_chunks(self, upload_id: str, total_chunks: int, final_object_key: str) -> str:
        if total_chunks <= 0:
            raise ValueError("total_chunks must be positive")
        target = self._path(final_object_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + ".tmp")
        with temp.open("wb") as output:
            for chunk_index in range(total_chunks):
                part = self._path(self.chunk_object_key(upload_id, chunk_index))
                with part.open("rb") as source:
                    while True:
                        block = source.read(1024 * 1024)
                        if not block:
                            break
                        output.write(block)
        temp.replace(target)
        return final_object_key

    def read_object(self, object_key: str) -> bytes:
        return self._path(object_key).read_bytes()


_upload_progress_store: RedisUploadProgressStore | LocalUploadProgressStore | None = None
_chunk_storage: MinioChunkStorage | LocalChunkStorage | None = None


def upload_storage_backend() -> str:
    """Return ``local`` or ``redis_minio``.

    ``auto`` (the default) falls back to the filesystem when the optional
    ``redis``/``minio`` packages are not installed, which keeps local
    development working without running those services.
    """
    configured = settings.resumable_upload_backend.strip().lower()
    if configured in {"local", "filesystem", "fs"}:
        return "local"
    if configured in {"redis", "minio", "redis_minio", "remote"}:
        return "redis_minio"
    try:
        import minio  # noqa: F401
        import redis  # noqa: F401
    except ModuleNotFoundError:
        return "local"
    return "redis_minio"


def get_upload_progress_store() -> RedisUploadProgressStore | LocalUploadProgressStore:
    global _upload_progress_store
    if _upload_progress_store is None:
        backend = upload_storage_backend()
        logger.info("resumable_upload_progress_store backend=%s", backend)
        _upload_progress_store = (
            LocalUploadProgressStore() if backend == "local" else RedisUploadProgressStore()
        )
    return _upload_progress_store


def get_chunk_storage() -> MinioChunkStorage | LocalChunkStorage:
    global _chunk_storage
    if _chunk_storage is None:
        backend = upload_storage_backend()
        logger.info("resumable_upload_chunk_storage backend=%s", backend)
        _chunk_storage = LocalChunkStorage() if backend == "local" else MinioChunkStorage()
    return _chunk_storage


def total_chunks_for(file_size: int, chunk_size: int) -> int:
    return max(1, math.ceil(file_size / chunk_size))


def validate_resumable_upload_resume(
    upload_id: str,
    meta: dict[str, str],
    *,
    file_md5: str,
    file_size: int,
) -> None:
    mismatches: list[str] = []
    if meta.get("file_md5") and meta["file_md5"] != file_md5:
        mismatches.append("file_md5")
    try:
        existing_size = int(meta.get("file_size", ""))
    except ValueError as exc:
        raise ValueError(f"Upload {upload_id} metadata is invalid; restart the upload") from exc
    if existing_size != file_size:
        mismatches.append("file_size")
    if mismatches:
        raise ValueError(
            f"Upload {upload_id} metadata does not match requested file: {', '.join(mismatches)}"
        )


def resumable_upload_status(
    db: Session,
    upload_id: str,
    *,
    store: RedisUploadProgressStore | LocalUploadProgressStore | None = None,
) -> ResumableUploadStatusResponse:
    progress_store = store or get_upload_progress_store()
    meta = progress_store.get_meta(upload_id)
    if not meta:
        raise ValueError(f"Upload {upload_id} not found")
    total_chunks = int(meta["total_chunks"])
    uploaded_chunks = progress_store.uploaded_chunks(upload_id, total_chunks)
    uploaded_set = set(uploaded_chunks)
    missing_chunks = [index for index in range(total_chunks) if index not in uploaded_set]
    asset = db.get(Asset, meta.get("asset_id", "")) if meta.get("asset_id") else None
    return ResumableUploadStatusResponse(
        upload_id=upload_id,
        file_md5=meta["file_md5"],
        filename=meta["filename"],
        file_size=int(meta["file_size"]),
        chunk_size=int(meta["chunk_size"]),
        total_chunks=total_chunks,
        uploaded_chunks=uploaded_chunks,
        missing_chunks=missing_chunks,
        uploaded_count=len(uploaded_chunks),
        complete=len(uploaded_chunks) == total_chunks,
        finalized=meta.get("status") == "finalized",
        asset=asset_to_response(asset) if asset else None,
    )


def init_resumable_asset_upload(
    db: Session,
    payload: ResumableUploadInitRequest,
) -> ResumableUploadStatusResponse:
    file_md5 = normalize_file_md5(payload.file_md5)
    if payload.file_size > settings.resumable_upload_max_bytes:
        raise ValueError(f"Uploaded file exceeds {settings.resumable_upload_max_bytes} bytes")
    chunk_size = min(max(payload.chunk_size, 1), settings.resumable_upload_chunk_size)
    total_chunks = total_chunks_for(payload.file_size, chunk_size)
    upload_id = file_md5
    store = get_upload_progress_store()
    existing = store.get_meta(upload_id)
    if existing:
        validate_resumable_upload_resume(upload_id, existing, file_md5=file_md5, file_size=payload.file_size)
    else:
        now = utc_now().isoformat()
        store.save_meta(
            upload_id,
            {
                "upload_id": upload_id,
                "file_md5": file_md5,
                "filename": payload.filename,
                "file_size": payload.file_size,
                "chunk_size": chunk_size,
                "total_chunks": total_chunks,
                "title": payload.title or "",
                "asset_type": payload.asset_type or "",
                "status": "uploading",
                "created_at": now,
                "updated_at": now,
            },
        )
    return resumable_upload_status(db, upload_id, store=store)


def upload_resumable_asset_chunk(
    db: Session,
    upload_id: str,
    *,
    chunk_index: int,
    data: bytes,
    content_type: str,
) -> ResumableUploadStatusResponse:
    upload_id = normalize_file_md5(upload_id)
    store = get_upload_progress_store()
    meta = store.get_meta(upload_id)
    if not meta:
        raise ValueError(f"Upload {upload_id} not found")
    if meta.get("status") == "finalized":
        return resumable_upload_status(db, upload_id, store=store)
    total_chunks = int(meta["total_chunks"])
    chunk_size = int(meta["chunk_size"])
    file_size = int(meta["file_size"])
    if chunk_index < 0 or chunk_index >= total_chunks:
        raise ValueError("chunk_index out of range")
    expected_size = chunk_size if chunk_index < total_chunks - 1 else file_size - chunk_size * (total_chunks - 1)
    if len(data) != expected_size:
        raise ValueError(f"Chunk {chunk_index} size mismatch: expected {expected_size}, got {len(data)}")
    storage = get_chunk_storage()
    storage.put_chunk(upload_id, chunk_index, data, content_type)
    store.mark_chunk_uploaded(upload_id, chunk_index)
    store.save_meta(upload_id, {"updated_at": utc_now().isoformat(), "status": "uploading"})
    return resumable_upload_status(db, upload_id, store=store)


def complete_resumable_asset_upload(
    db: Session,
    upload_id: str,
    payload: ResumableUploadCompleteRequest,
) -> ResumableUploadStatusResponse:
    upload_id = normalize_file_md5(upload_id)
    store = get_upload_progress_store()
    meta = store.get_meta(upload_id)
    if not meta:
        raise ValueError(f"Upload {upload_id} not found")
    if meta.get("status") == "finalized":
        return resumable_upload_status(db, upload_id, store=store)
    status = resumable_upload_status(db, upload_id, store=store)
    if status.missing_chunks:
        raise ValueError(f"Upload is incomplete; missing chunks: {status.missing_chunks[:10]}")
    storage = get_chunk_storage()
    final_key = meta.get("final_object_key") or storage.final_object_key(upload_id, meta["filename"])
    storage.compose_chunks(upload_id, int(meta["total_chunks"]), final_key)
    raw = storage.read_object(final_key)
    import hashlib

    if hashlib.md5(raw).hexdigest() != upload_id:
        raise ValueError("Merged object MD5 does not match upload_id")
    parsed = parse_uploaded_asset(
        filename=meta["filename"],
        raw=raw,
        title=payload.title or meta.get("title") or None,
        asset_type=payload.asset_type or meta.get("asset_type") or None,
    )
    asset = create_asset(
        db,
        AssetCreate(
            title=parsed.title,
            asset_type=parsed.asset_type,
            content=parsed.content,
        ),
    )
    store.save_meta(
        upload_id,
        {
            "status": "finalized",
            "asset_id": asset.id,
            "final_object_key": final_key,
            "updated_at": utc_now().isoformat(),
        },
    )
    return resumable_upload_status(db, upload_id, store=store)


def list_todos(db: Session, project_id: str) -> list[TodoResponse]:
    get_project(db, project_id)
    todos = db.scalars(select(Todo).where(Todo.project_id == project_id).order_by(desc(Todo.updated_at))).all()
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


def list_memory(db: Session, project_id: str) -> list[MemoryRecordResponse]:
    get_project(db, project_id)
    return list_layered_memories(db, project_id)


def run_to_detail(run: ResearchRun) -> ResearchRunDetailResponse:
    return ResearchRunDetailResponse(
        id=run.id,
        project_id=run.project_id,
        session_id=run.session_id,
        sequence_id=run.sequence_id,
        todo_id=run.todo_id,
        query=run.query,
        status=run.status,
        trace_id=run.trace_id,
        answer_text=run.answer_text,
        created_at=run.created_at,
        updated_at=run.updated_at,
        context=BuildContextResponse(**run.context_payload),
        plan=PlanTasksResponse(**run.plan_payload),
        retrieval=RetrieveResponse(**run.retrieval_payload),
        answer=AnswerResponse(**run.answer_payload),
        memory=ConsolidateMemoryResponse(**run.memory_payload),
    )


def list_session_runs(db: Session, project_id: str, session_id: str) -> list[ResearchRunDetailResponse]:
    get_chat_session(db, project_id, session_id)
    runs = db.scalars(
        select(ResearchRun)
        .where(ResearchRun.project_id == project_id, ResearchRun.session_id == session_id)
        .order_by(ResearchRun.sequence_id)
    ).all()
    return [run_to_detail(run) for run in runs]


def get_run(db: Session, run_id: str) -> ResearchRunDetailResponse:
    run = db.get(ResearchRun, run_id)
    if run is None:
        raise ValueError("Run not found")
    return run_to_detail(run)


def recent_session_context(db: Session, project_id: str, session_id: str) -> str:
    runs = db.scalars(
        select(ResearchRun)
        .where(ResearchRun.project_id == project_id, ResearchRun.session_id == session_id)
        .order_by(desc(ResearchRun.sequence_id))
        .limit(4)
    ).all()
    if not runs:
        return "- no prior turns yet"
    lines: list[str] = []
    for run in reversed(runs):
        lines.append(f"- 用户#{run.sequence_id}: {compact_text(run.query, 120)}")
        lines.append(f"  助手#{run.sequence_id}: {compact_text(run.answer_text, 160)}")
    return "\n".join(lines)


def context_excerpt(text: str, empty_text: str, limit: int = 1200) -> str:
    compact = text.strip()
    if not compact:
        return empty_text
    return compact[:limit].strip()


def asset_scope_summary(assets: list[Asset], limit: int = 8) -> str:
    if not assets:
        return "- no assets yet"
    return "\n".join(
        f"- {asset.title} ({asset.asset_type})"
        for asset in assets[:limit]
    )

























#把依赖上下文的问题改成独立问题

#给某些领域问题补充同义词、相关表达、技术词

#把具体问题抽象成更上层的问题，避免只搜到特别局部的词，帮助找更概括性的背景材料

#先生成一个“假想答案/假想文档”,再用这个假想文档去检索

#偏向关键词检索，提取更适合 BM25/jieba 的查询词



#基于用户原始问题生成多个查询版本

#把 QueryRewriteResponse 里的 variants 取出来，形成查询列表



#多个 query 检出来的结果可能重复，它会根据：chunk_idscorequery variant 权重合并去重，形成最终 evidence candidates。


















def build_context(
    db: Session,
    request: TurnScopedRequest,
    *,
    project: Project,
    session: ChatSession,
    assets: list[Asset],
    todo: Todo | None,
) -> BuildContextResponse:
    memory_bundle = build_memory_context_bundle(db, project.id, session.id, request.user_query)
    session_context = context_excerpt(
        recent_session_context(db, project.id, session.id),
        "- no prior turns yet",
        limit=900,
    )
    working_context = memory_bundle.working_text
    episodic_context = context_excerpt(memory_bundle.episodic_text, "- no episodic memory yet", limit=1200)
    semantic_context = context_excerpt(memory_bundle.semantic_text, "- no semantic memory yet", limit=1200)
    asset_scope = asset_scope_summary(assets)
    todo_line = todo.title if todo else "未指定 TODO"
    task_goal = todo.description if todo and todo.description else request.user_query
    packed_context = "\n\n".join(
        [
            "## System Rules",
            "你是一个本地知识型 Research Copilot。遵循 plan-and-solve：先定义目标，再检索证据，再结合记忆求解。",
            "只能使用当前项目记忆和全局知识资产回答，不要编造引用。",
            "## Task Goal",
            f"项目：{project.title}\n任务目标：{task_goal}\n当前 TODO：{todo_line}\n轮次：{request.sequence_id}",
            "## Session Working Set",
            session_context,
            "## Working Memory",
            working_context,
            "## Episodic Memory",
            episodic_context,
            "## Semantic Memory",
            semantic_context,
            "## Knowledge Scope",
            f"当前全局资产数：{len(assets)}\n{asset_scope}",
            "## Current Query",
            request.user_query,
        ]
    )
    return BuildContextResponse(
        project_id=project.id,
        session_id=session.id,
        sequence_id=request.sequence_id,
        instruction_context="plan-and-solve：先定义目标，再检索证据，再结合记忆给出带引用答案。",
        session_context=session_context,
        evidence_context=f"Global assets available: {len(assets)}\n{asset_scope}",
        task_state_context=f"Task goal: {task_goal}\nTODO: {todo_line}\nUser query: {request.user_query}",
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




def resolve_assets(db: Session) -> list[Asset]:
    return db.scalars(select(Asset).order_by(desc(Asset.updated_at))).all()

#拿这些 query 去检索




def plan_live_tool_route(request: TurnScopedRequest, route: LiveToolRoute) -> PlanTasksResponse:
    planner_label = "LLM Tool Planner" if route.planner_mode == "llm_tool_planner" else "Router"
    tasks = [
        ResearchTask(
            task_id="task-1",
            title="Select skill",
            goal=f"识别问题意图并选择技能：{route.skill}",
            task_type="route",
            output_key="selected_skill",
            status="completed",
        ),
        ResearchTask(
            task_id="task-2",
            title="Call live tool",
            goal=f"调用工具 {route.tool_name} 获取实时或公开数据。",
            task_type="tool",
            depends_on=["task-1"],
            output_key="tool_result",
        ),
        ResearchTask(
            task_id="task-3",
            title="Synthesize answer",
            goal="基于工具返回结果生成答案并保留来源。",
            task_type="synthesize",
            depends_on=["task-2"],
            output_key="final_answer",
        ),
    ]
    return PlanTasksResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        planner_mode=route.planner_mode,
        plan_summary=(
            f"{planner_label} 判断本轮属于 {route.intent}，选择 skill={route.skill}，"
            f"tool={route.tool_name}。理由：{route.reason}"
        ),
        search_queries=[request.user_query],
        tasks=tasks,
    )


def live_tool_failure(route: LiveToolRoute, error: Exception) -> LiveToolResult:
    return LiveToolResult(
        answer=(
            f"我识别到这个问题应使用 {route.tool_name} 工具处理，但工具调用失败：{error}。\n"
            "请稍后重试，或补充本地资料后改用项目知识库检索。"
        ),
        evidence=[],
        metadata={"error": str(error), "tool": route.tool_name, "skill": route.skill},
    )


def evidence_from_live_tool(
    request: TurnScopedRequest,
    result: LiveToolResult,
) -> RetrieveResponse:
    evidence_items = [
        EvidenceItem(
            asset_id="live-tool",
            chunk_id=f"live-{index}-{slugify(item.title)}",
            label=f"C{index}",
            title=item.title,
            snippet=item.snippet[:320],
            source_path=item.source_path,
            score=round(item.score, 4),
            tags=item.tags,
        )
        for index, item in enumerate(result.evidence, start=1)
    ]
    return RetrieveResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        retrieval_mode="live_tool",
        evidence_items=evidence_items,
    )


def answer_from_live_tool(
    request: TurnScopedRequest,
    route: LiveToolRoute,
    result: LiveToolResult,
    retrieval: RetrieveResponse,
) -> AnswerResponse:
    answer = result.answer
    tool_error = bool(result.metadata.get("error"))
    if tool_error or not retrieval.evidence_items:
        fallback = try_direct_llm_answer(
            request,
            reason=f"{route.tool_name} did not return usable evidence",
            tool_payload={
                "route": {
                    "intent": route.intent,
                    "skill": route.skill,
                    "tool_name": route.tool_name,
                    "reason": route.reason,
                },
                "tool_answer": result.answer,
                "tool_metadata": result.metadata,
            },
        )
        if fallback:
            result.metadata["direct_llm_fallback"] = True
            answer = fallback
    elif settings.llm_provider == "deepseek" and settings.llm_api_key:
        try:
            answer = llm_live_tool_answer(route, request, result, retrieval)
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            answer = result.answer
    if contains_restrictive_fallback_text(answer):
        fallback = try_direct_llm_answer(
            request,
            reason=f"{route.tool_name} answer was not usable",
            tool_payload={
                "route": {
                    "intent": route.intent,
                    "skill": route.skill,
                    "tool_name": route.tool_name,
                    "reason": route.reason,
                },
                "tool_answer": result.answer,
                "tool_metadata": result.metadata,
            },
        )
        if fallback:
            result.metadata["direct_llm_fallback"] = True
            answer = fallback
    return AnswerResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        answer=answer,
        citations=[] if result.metadata.get("direct_llm_fallback") else citations_from_evidence(retrieval.evidence_items),
    )


def execute_live_tool_plan(
    request: TurnScopedRequest,
    route: LiveToolRoute,
    *,
    on_step: Callable[[PlanExecutionStep], None] | None = None,
) -> tuple[PlanTasksResponse, RetrieveResponse, AnswerResponse]:
    plan = plan_live_tool_route(request, route)
    trace: list[PlanExecutionStep] = []

    def append_step(step: PlanExecutionStep) -> None:
        trace.append(step)
        if on_step is not None:
            on_step(step)

    append_step(
        PlanExecutionStep(
            step_id="step-1",
            task_id="task-1",
            title="Route request",
            action="route",
            summary=(
                f"识别为 {route.intent}，选择 skill={route.skill}，"
                f"tool={route.tool_name}，confidence={route.confidence:.2f}。"
            ),
        )
    )
    append_step(
        PlanExecutionStep(
            step_id="step-2",
            task_id="task-2",
            title="Call live tool",
            action="tool_call",
            summary=f"调用 {route.tool_name}，因为：{route.reason}",
            search_queries=[request.user_query],
        )
    )
    failed = False
    try:
        result = execute_live_tool(route, request.user_query)
    except (httpx.HTTPError, ValueError) as exc:
        failed = True
        result = live_tool_failure(route, exc)
    retrieval = evidence_from_live_tool(request, result)
    append_step(
        PlanExecutionStep(
            step_id="step-3",
            task_id="task-2",
            title="Tool result",
            action="tool_result",
            summary=(
                f"工具返回 {len(retrieval.evidence_items)} 条来源。"
                if not failed
                else f"工具调用失败：{result.metadata.get('error', '')}；将尝试直接模型兜底。"
            ),
            status="failed" if failed else "completed",
            evidence_labels=evidence_labels(retrieval),
        )
    )
    answer = answer_from_live_tool(request, route, result, retrieval)
    synthesize_summary = "基于实时/公开工具结果生成答案。"
    if result.metadata.get("direct_llm_fallback"):
        synthesize_summary = "工具未返回可用结果，已启用直接模型兜底回答。"
    elif failed:
        synthesize_summary = "工具未返回可用结果，生成可解释的失败答复。"
    append_step(
        PlanExecutionStep(
            step_id="step-4",
            task_id="task-3",
            title="Synthesize answer",
            action="synthesize",
            summary=synthesize_summary,
            evidence_labels=evidence_labels(retrieval),
        )
    )
    updated_tasks = [
        task.model_copy(update={"status": "failed" if failed and task.task_id == "task-2" else "completed"})
        for task in plan.tasks
    ]
    plan = plan.model_copy(
        update={
            "tasks": updated_tasks,
            "execution_trace": trace,
            "solver_summary": (
                f"Router 完成工具路由，使用 skill={route.skill}，tool={route.tool_name}，"
                f"最终保留 {len(retrieval.evidence_items)} 条来源。"
            ),
            "replan_count": 0,
            "replan_reason": "",
        }
    )
    return plan, retrieval, answer






def create_plan_react_mcp_client() -> MCPClient:
    return create_github_mcp_client()


def limited_json(value: object, limit: int = 1600) -> str:
    return compact_text(json.dumps(value, ensure_ascii=False, default=str), limit)


def mcp_list_capability(client: MCPClient, method_name: str) -> list[dict[str, Any]]:
    try:
        if method_name == "tools":
            return client.list_tools()
        if method_name == "resources":
            return client.list_resources()
        if method_name == "prompts":
            return client.list_prompts()
    except MCPError as exc:
        logger.warning("mcp_list_capability_failed server=%s method=%s error=%s", client.config.name, method_name, exc)
    return []


def mcp_catalog_payload(client: MCPClient) -> dict[str, object]:
    tools = mcp_list_capability(client, "tools")
    resources = mcp_list_capability(client, "resources")
    prompts = mcp_list_capability(client, "prompts")
    return {
        "servers": [
            {
                "name": client.config.name,
                "transport": client.config.transport,
                "server_info": client.server_info,
                "tools": tools,
                "resources": resources,
                "prompts": prompts,
            }
        ]
    }


def mcp_catalog_prompt(catalog: dict[str, object]) -> str:
    servers = catalog.get("servers") or []
    summaries = []
    server_iter = servers if isinstance(servers, list) else []
    for server in server_iter:
        if not isinstance(server, dict):
            continue
        summaries.append(
            {
                "name": server.get("name"),
                "tools": [
                    {
                        "name": item.get("name"),
                        "description": compact_text(str(item.get("description") or ""), 180),
                        "inputSchema": item.get("inputSchema") or item.get("input_schema") or {},
                        "annotations": item.get("annotations") or {},
                    }
                    for item in (server.get("tools") or [])[:30]
                    if isinstance(item, dict)
                ],
                "resources": [
                    {
                        "uri": item.get("uri"),
                        "name": item.get("name"),
                        "description": compact_text(str(item.get("description") or ""), 160),
                        "mimeType": item.get("mimeType"),
                    }
                    for item in (server.get("resources") or [])[:30]
                    if isinstance(item, dict)
                ],
                "prompts": [
                    {
                        "name": item.get("name"),
                        "description": compact_text(str(item.get("description") or ""), 160),
                        "arguments": item.get("arguments") or [],
                    }
                    for item in (server.get("prompts") or [])[:30]
                    if isinstance(item, dict)
                ],
            }
        )
    return limited_json({"servers": summaries}, 6000)


def llm_plan_react_plan(
    request: TurnScopedRequest,
    context: BuildContextResponse,
    catalog: dict[str, object],
) -> PlanTasksResponse:
    if not llm_available():
        raise ValueError("plan_react_mcp requires LLM_PROVIDER=deepseek and a non-empty LLM_API_KEY.")
    response = httpx.post(
        f"{settings.llm_api_base.rstrip('/')}/chat/completions",
        headers=llm_headers(),
        json={
            "model": settings.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是 Research Copilot 的 Plan-ReAct-MCP planner。"
                        "只返回 JSON 对象，不要 Markdown。你要先输出计划，不要直接回答。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "请基于用户问题、项目上下文和 MCP 能力目录输出执行计划。\n\n"
                        "JSON schema：{"
                        '"plan_summary":"一句话计划",'
                        '"tasks":[{"task_id":"task-1","title":"节点标题","goal":"节点目标",'
                        '"success_criteria":"何时完成该节点","max_iterations":4}]}。\n\n'
                        "约束：\n"
                        f"- 最多 {settings.plan_react_max_tasks} 个任务。\n"
                        f"- 每个任务 max_iterations 默认 {settings.plan_react_default_node_iterations}，范围 1-8。\n"
                        "- 每个任务后续会独立执行 thought -> action -> observation 循环。\n"
                        "- 如果问题需要 GitHub 信息，计划应使用 GitHub MCP 能力。\n\n"
                        f"用户问题：{request.user_query}\n\n"
                        f"项目上下文：\n{context.packed_context[:5000]}\n\n"
                        f"MCP 能力目录：\n{mcp_catalog_prompt(catalog)}"
                    ),
                },
            ],
            "temperature": 0.1,
            "max_tokens": 1000,
        },
        timeout=settings.plan_react_llm_timeout_seconds,
    )
    response.raise_for_status()
    payload = json.loads(extract_json_object(str(response.json()["choices"][0]["message"]["content"]).strip()))
    tasks_payload = payload.get("tasks") or []
    if not isinstance(tasks_payload, list) or not tasks_payload:
        raise ValueError("Plan-ReAct planner did not return any tasks")
    tasks: list[ResearchTask] = []
    for index, item in enumerate(tasks_payload[: max(settings.plan_react_max_tasks, 1)], start=1):
        if not isinstance(item, dict):
            continue
        max_iterations = item.get("max_iterations", settings.plan_react_default_node_iterations)
        try:
            max_iterations_int = max(1, min(8, int(max_iterations)))
        except (TypeError, ValueError):
            max_iterations_int = settings.plan_react_default_node_iterations
        tasks.append(
            ResearchTask(
                task_id=str(item.get("task_id") or f"task-{index}"),
                title=compact_text(str(item.get("title") or f"Plan node {index}"), 120),
                goal=compact_text(str(item.get("goal") or request.user_query), 500),
                task_type="plan_react_node",
                depends_on=[f"task-{index - 1}"] if index > 1 else [],
                output_key=f"node_{index}_result",
                success_criteria=compact_text(str(item.get("success_criteria") or "节点观察足以支持最终回答。"), 500),
                max_iterations=max_iterations_int,
                metadata={"planner": "llm_plan_react_mcp"},
            )
        )
    if not tasks:
        raise ValueError("Plan-ReAct planner returned invalid tasks")
    return PlanTasksResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        planner_mode="plan_react_mcp",
        plan_summary=compact_text(str(payload.get("plan_summary") or "先规划，再逐节点执行 ReAct + MCP。"), 500),
        search_queries=[],
        tasks=tasks,
    )


def plan_react_decision_from_payload(payload: dict[str, object]) -> PlanReactDecision:
    arguments = payload.get("arguments") or {}
    if not isinstance(arguments, dict):
        arguments = {}
    return PlanReactDecision(
        thought=compact_text(str(payload.get("thought") or ""), 500),
        action=str(payload.get("action") or "").strip(),
        server=str(payload.get("server") or "github").strip() or "github",
        capability_type=str(payload.get("capability_type") or "").strip().lower(),
        name=str(payload.get("name") or "").strip(),
        arguments=dict(arguments),
        is_done=planner_truthy(payload.get("is_done", False)),
        answer_fragment=compact_text(str(payload.get("answer_fragment") or ""), 1200),
    )


def llm_plan_react_next_step(
    request: TurnScopedRequest,
    context: BuildContextResponse,
    catalog: dict[str, object],
    task: ResearchTask,
    history: list[dict[str, object]],
) -> PlanReactDecision:
    response = httpx.post(
        f"{settings.llm_api_base.rstrip('/')}/chat/completions",
        headers=llm_headers(),
        json={
            "model": settings.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是 Research Copilot 的 ReAct 执行器。只能返回 JSON 对象，不要 Markdown。"
                        "每轮先简短 thought，再选择一个 MCP action 或结束当前节点。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "输出 JSON schema：{"
                        '"thought":"简短思考",'
                        '"action":"mcp_call|final_answer|stop",'
                        '"server":"github",'
                        '"capability_type":"tool|resource|prompt",'
                        '"name":"工具名/资源URI/提示词名",'
                        '"arguments":{},'
                        '"is_done":false,'
                        '"answer_fragment":"节点完成时的阶段性结论"}。\n\n'
                        "规则：\n"
                        "- 需要调用 MCP 时 action=mcp_call，并填写 capability_type/name/arguments。\n"
                        "- resource 的 name 填 uri；prompt 的 name 填 prompt name。\n"
                        "- 当前节点已经满足 success_criteria 时，is_done=true。\n"
                        "- 每轮最多选择一个 action。\n\n"
                        f"用户问题：{request.user_query}\n\n"
                        f"当前节点：{task.model_dump(mode='json')}\n\n"
                        f"项目上下文：\n{context.packed_context[:3000]}\n\n"
                        f"MCP 能力目录：\n{mcp_catalog_prompt(catalog)}\n\n"
                        f"已有 action/observation：\n{limited_json(history[-10:], 5000)}"
                    ),
                },
            ],
            "temperature": 0.1,
            "max_tokens": 800,
        },
        timeout=settings.plan_react_llm_timeout_seconds,
    )
    response.raise_for_status()
    payload = json.loads(extract_json_object(str(response.json()["choices"][0]["message"]["content"]).strip()))
    if not isinstance(payload, dict):
        raise ValueError("Plan-ReAct decision must be a JSON object")
    return plan_react_decision_from_payload(payload)


def mcp_tool_by_name(catalog: dict[str, object], server_name: str, tool_name: str) -> dict[str, object]:
    for server in catalog.get("servers") or []:
        if not isinstance(server, dict) or str(server.get("name")) != server_name:
            continue
        for tool in server.get("tools") or []:
            if isinstance(tool, dict) and str(tool.get("name")) == tool_name:
                return dict(tool)
    return {}


def mcp_tool_is_read_only(tool: dict[str, object], tool_name: str) -> bool:
    annotations = tool.get("annotations") or {}
    if isinstance(annotations, dict) and planner_truthy(annotations.get("readOnlyHint", False)):
        return True
    if planner_truthy(tool.get("readOnlyHint", False)):
        return True
    return tool_name.lower().startswith(("get", "list", "search", "read"))


def side_effect_tool_allowed(tool_name: str) -> bool:
    return tool_name in set(settings.mcp_github_allowed_side_effect_tools)


def summarize_mcp_result(result: dict[str, Any]) -> str:
    content = result.get("content")
    if isinstance(content, list):
        parts = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if "text" in item:
                parts.append(str(item.get("text") or ""))
            elif "resource" in item:
                parts.append(limited_json(item.get("resource"), 800))
            else:
                parts.append(limited_json(item, 800))
        if parts:
            return compact_text("\n".join(parts), 3000)
    contents = result.get("contents")
    if isinstance(contents, list):
        parts = []
        for item in contents:
            if not isinstance(item, dict):
                continue
            parts.append(str(item.get("text") or item.get("blob") or limited_json(item, 800)))
        if parts:
            return compact_text("\n".join(parts), 3000)
    messages = result.get("messages")
    if isinstance(messages, list):
        return compact_text(limited_json(messages, 3000), 3000)
    return limited_json(result, 3000)


def execute_mcp_decision(
    client: MCPClient,
    catalog: dict[str, object],
    decision: PlanReactDecision,
) -> PlanReactObservation:
    capability = decision.capability_type.rstrip("s")
    server = decision.server or "github"
    if server != client.config.name:
        raise ValueError(f"Unsupported MCP server: {server}")
    if capability == "tool":
        tool = mcp_tool_by_name(catalog, server, decision.name)
        read_only = mcp_tool_is_read_only(tool, decision.name)
        if not read_only and not side_effect_tool_allowed(decision.name):
            return PlanReactObservation(
                server=server,
                capability_type="tool",
                name=decision.name,
                summary=f"阻断有副作用 MCP tool：{decision.name}",
                content=f"工具 {decision.name} 不是 read-only，且不在 MCP_GITHUB_ALLOWED_SIDE_EFFECT_TOOLS allowlist 中。",
                metadata={"risk": "side_effect", "read_only": False, "blocked": True},
                status="blocked",
            )
        result = client.call_tool(decision.name, decision.arguments)
        return PlanReactObservation(
            server=server,
            capability_type="tool",
            name=decision.name,
            summary=f"调用 MCP tool：{decision.name}",
            content=summarize_mcp_result(result),
            metadata={"risk": "read_only" if read_only else "side_effect_allowed", "raw": result},
        )
    if capability == "resource":
        uri = decision.name or str(decision.arguments.get("uri") or "")
        result = client.read_resource(uri)
        return PlanReactObservation(
            server=server,
            capability_type="resource",
            name=uri,
            summary=f"读取 MCP resource：{uri}",
            content=summarize_mcp_result(result),
            metadata={"risk": "read_only", "raw": result},
        )
    if capability == "prompt":
        result = client.get_prompt(decision.name, decision.arguments)
        return PlanReactObservation(
            server=server,
            capability_type="prompt",
            name=decision.name,
            summary=f"读取 MCP prompt：{decision.name}",
            content=summarize_mcp_result(result),
            metadata={"risk": "read_only", "raw": result},
        )
    raise ValueError(f"Unsupported MCP capability_type: {decision.capability_type}")


def plan_react_evidence_item(
    request: TurnScopedRequest,
    observation: PlanReactObservation,
    *,
    index: int,
    step_id: str,
) -> EvidenceItem:
    return EvidenceItem(
        asset_id=f"mcp:{observation.server}",
        chunk_id=f"{step_id}:{observation.capability_type}:{observation.name}",
        label=f"C{index}",
        title=f"{observation.server}.{observation.capability_type}:{observation.name}",
        snippet=observation.content[:320],
        source_path=f"mcp://{observation.server}/{observation.capability_type}/{observation.name}",
        score=1.0,
        tags=["mcp", observation.server, observation.capability_type, request.project_id],
    )


def llm_plan_react_final_answer(
    request: TurnScopedRequest,
    context: BuildContextResponse,
    plan: PlanTasksResponse,
    history: list[dict[str, object]],
    evidence_items: list[EvidenceItem],
) -> str:
    response = httpx.post(
        f"{settings.llm_api_base.rstrip('/')}/chat/completions",
        headers=llm_headers(),
        json={
            "model": settings.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是 Research Copilot。请基于 Plan-ReAct-MCP 的观察结果回答用户。"
                        "如果引用 MCP observation，请使用 [C1] 这类 citation 标签。不要编造未观察到的事实。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"用户问题：{request.user_query}\n\n"
                        f"项目上下文：\n{context.packed_context[:3000]}\n\n"
                        f"执行计划：\n{plan_text(plan.tasks)}\n\n"
                        f"执行观察：\n{limited_json(history, 9000)}\n\n"
                        f"可引用证据：\n{evidence_brief_text(evidence_items)}\n\n"
                        "请用简洁中文输出最终答案、关键依据和下一步建议。"
                    ),
                },
            ],
            "temperature": 0.2,
            "max_tokens": 900,
        },
        timeout=settings.plan_react_llm_timeout_seconds,
    )
    response.raise_for_status()
    return str(response.json()["choices"][0]["message"]["content"]).strip()


def execute_plan_react_mcp(
    db: Session,
    request: TurnScopedRequest,
    context: BuildContextResponse,
    *,
    on_plan: Callable[[PlanTasksResponse], None] | None = None,
    on_step: Callable[[PlanExecutionStep], None] | None = None,
) -> tuple[PlanTasksResponse, RetrieveResponse, AnswerResponse]:
    del db
    if not llm_available():
        raise ValueError("plan_react_mcp requires LLM_PROVIDER=deepseek and a non-empty LLM_API_KEY.")
    trace: list[PlanExecutionStep] = []
    history: list[dict[str, object]] = []
    evidence_items: list[EvidenceItem] = []

    def append_step(step: PlanExecutionStep) -> None:
        trace.append(step)
        if on_step is not None:
            on_step(step)

    with create_plan_react_mcp_client() as client:
        catalog = mcp_catalog_payload(client)
        plan = llm_plan_react_plan(request, context, catalog)
        if on_plan is not None:
            on_plan(plan)
        for task_index, task in enumerate(plan.tasks, start=1):
            append_step(
                PlanExecutionStep(
                    step_id=f"{task.task_id}-start",
                    task_id=task.task_id,
                    title=f"Start node: {task.title}",
                    action="plan_node_start",
                    summary=f"{task.goal} 完成标准：{task.success_criteria}",
                    metadata={"max_iterations": task.max_iterations, "node_index": task_index},
                )
            )
            node_done = False
            for iteration in range(1, max(task.max_iterations, 1) + 1):
                decision = llm_plan_react_next_step(request, context, catalog, task, history)
                action_metadata = {
                    "thought": decision.thought,
                    "server": decision.server,
                    "capability_type": decision.capability_type,
                    "name": decision.name,
                    "arguments": decision.arguments,
                    "is_done": decision.is_done,
                    "answer_fragment": decision.answer_fragment,
                }
                append_step(
                    PlanExecutionStep(
                        step_id=f"{task.task_id}-react-{iteration}",
                        task_id=task.task_id,
                        title=f"ReAct action: {decision.action or 'stop'}",
                        action="react_action",
                        summary=(
                            f"thought={decision.thought or '未提供'}; "
                            f"action={decision.action or 'stop'}; "
                            f"target={decision.server}.{decision.capability_type}:{decision.name}"
                        ),
                        metadata=action_metadata,
                    )
                )
                history.append({"kind": "action", "task_id": task.task_id, "iteration": iteration, **action_metadata})
                if decision.is_done or decision.action not in {"mcp_call", "tool", "call_tool", "resource", "prompt", "mcp"}:
                    node_done = True
                    append_step(
                        PlanExecutionStep(
                            step_id=f"{task.task_id}-complete-{iteration}",
                            task_id=task.task_id,
                            title=f"Complete node: {task.title}",
                            action="plan_node_complete",
                            summary=decision.answer_fragment or "当前节点已结束。",
                            metadata={"reason": "is_done" if decision.is_done else "non_mcp_action"},
                        )
                    )
                    history.append(
                        {
                            "kind": "node_complete",
                            "task_id": task.task_id,
                            "iteration": iteration,
                            "answer_fragment": decision.answer_fragment,
                        }
                    )
                    break
                try:
                    observation = execute_mcp_decision(client, catalog, decision)
                except (MCPError, ValueError, TypeError) as exc:
                    observation = PlanReactObservation(
                        server=decision.server or "github",
                        capability_type=decision.capability_type or "unknown",
                        name=decision.name or "",
                        summary=f"MCP 调用失败：{exc}",
                        content=f"MCP 调用失败：{exc}",
                        metadata={"error": str(exc)},
                        status="failed",
                    )
                step_action = "blocked_tool" if observation.status == "blocked" else "mcp_observation"
                step_status = "failed" if observation.status == "failed" else "completed"
                step_id = f"{task.task_id}-observation-{iteration}"
                if observation.status != "blocked":
                    evidence_items.append(
                        plan_react_evidence_item(
                            request,
                            observation,
                            index=len(evidence_items) + 1,
                            step_id=step_id,
                        )
                    )
                history.append(
                    {
                        "kind": "observation",
                        "task_id": task.task_id,
                        "iteration": iteration,
                        "server": observation.server,
                        "capability_type": observation.capability_type,
                        "name": observation.name,
                        "summary": observation.summary,
                        "content": observation.content[:1600],
                        "metadata": observation.metadata,
                        "status": observation.status,
                    }
                )
                append_step(
                    PlanExecutionStep(
                        step_id=step_id,
                        task_id=task.task_id,
                        title=f"MCP observation: {observation.name}",
                        action=step_action,
                        summary=f"{observation.summary} {compact_text(observation.content, 220)}",
                        status=step_status,
                        evidence_labels=[item.label for item in evidence_items],
                        metadata={
                            "server": observation.server,
                            "capability_type": observation.capability_type,
                            "name": observation.name,
                            "risk": observation.metadata.get("risk", ""),
                            "blocked": observation.metadata.get("blocked", False),
                            "observation_status": observation.status,
                        },
                    )
                )
            if not node_done:
                append_step(
                    PlanExecutionStep(
                        step_id=f"{task.task_id}-max-iterations",
                        task_id=task.task_id,
                        title=f"Complete node: {task.title}",
                        action="plan_node_complete",
                        summary=f"节点达到最大循环次数 {task.max_iterations}，进入下一节点。",
                        status="skipped",
                        metadata={"reason": "max_iterations"},
                    )
                )
        answer_text = llm_plan_react_final_answer(request, context, plan, history, evidence_items)
        retrieval = RetrieveResponse(
            project_id=request.project_id,
            session_id=request.session_id,
            sequence_id=request.sequence_id,
            retrieval_mode="mcp_plan_react",
            evidence_items=evidence_items,
        )
        answer = AnswerResponse(
            project_id=request.project_id,
            session_id=request.session_id,
            sequence_id=request.sequence_id,
            answer=answer_text,
            citations=citations_from_evidence(evidence_items),
        )
        plan = plan.model_copy(
            update={
                "tasks": mark_tasks_completed(plan.tasks),
                "execution_trace": trace,
                "solver_summary": (
                    f"Plan-ReAct-MCP 完成 {len(plan.tasks)} 个计划节点，"
                    f"记录 {len([item for item in history if item.get('kind') == 'action'])} 次 ReAct 决策，"
                    f"保留 {len(evidence_items)} 条 MCP 观察证据。"
                ),
                "replan_count": 0,
                "replan_reason": "",
            }
        )
        return plan, retrieval, answer


def append_agent_evidence(existing: list[EvidenceItem], new_items: list[EvidenceItem]) -> list[EvidenceItem]:
    updated = list(existing)
    for item in new_items:
        next_label = f"C{len(updated) + 1}"
        updated.append(item.model_copy(update={"label": next_label}))
    return updated


def observation_from_live_result(
    request: TurnScopedRequest,
    result: LiveToolResult,
    *,
    tool_name: str,
) -> AgentToolObservation:
    retrieval = evidence_from_live_tool(request, result)
    return AgentToolObservation(
        tool_name=tool_name,
        summary=f"{tool_name} 返回 {len(retrieval.evidence_items)} 条来源。",
        content=result.answer,
        evidence_items=retrieval.evidence_items,
        metadata=result.metadata,
    )


def safe_calculate(expression: str) -> float:
    allowed_binary = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b,
        ast.Mod: lambda a, b: a % b,
        ast.Pow: lambda a, b: a**b,
    }
    allowed_unary = {
        ast.UAdd: lambda a: a,
        ast.USub: lambda a: -a,
    }

    def eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_binary:
            left = eval_node(node.left)
            right = eval_node(node.right)
            return float(allowed_binary[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_unary:
            return float(allowed_unary[type(node.op)](eval_node(node.operand)))
        raise ValueError("只支持简单算术表达式")

    if not re.fullmatch(r"[0-9\s+\-*/().%]+", expression):
        raise ValueError("算术表达式包含不支持的字符")
    return eval_node(ast.parse(expression, mode="eval"))


def agent_final_answer_from_history(
    request: TurnScopedRequest,
    history: list[dict[str, object]],
    final_text: str,
    evidence_items: list[EvidenceItem],
) -> str:
    if final_text.strip():
        return final_text.strip()
    lines = ["Agent 已完成多步工具调用。"]
    observation_text = summarize_agent_observations(history)
    if observation_text:
        lines.extend(["", observation_text])
    if evidence_items:
        labels = ", ".join(item.label for item in evidence_items[:3])
        lines.append(f"\n引用：{labels}")
    return "\n".join(lines)


def live_tool_catalog() -> list[dict[str, object]]:
    catalog: list[dict[str, object]] = [
        {
            "tool_name": "weather_lookup",
            "skill": "weather_qa",
            "intent": "realtime_weather",
            "description": "查询当前或近期天气事实。适用于天气、气温、降水、风速，以及基于天气事实的出行/穿衣/活动适宜性判断。",
            "arguments": {"query": "用户原始问题，必须包含或可从上下文推断地点。"},
        }
    ]
    if settings.public_web_search_enabled:
        catalog.append(
            {
                "tool_name": "public_web_search",
                "skill": "public_web_qa",
                "intent": "public_web_lookup",
                "description": "查询公开网络资料。适用于最新消息、官网信息、公开事实、非本项目资料的问题。",
                "arguments": {"query": "用户原始问题或等价检索问题。"},
            }
        )
    catalog.append(
        {
            "tool_name": "local_project_rag",
            "skill": "project_research_qa",
            "intent": "local_project_research",
            "description": "不调用实时工具，转入本项目知识库、上传资产、会话记忆、TODO 和本地 RAG/plan-and-solve 流程。",
            "arguments": {},
        }
    )
    return catalog


def tool_planner_context_summary(request: TurnScopedRequest, context: BuildContextResponse) -> dict[str, object]:
    return {
        "has_selected_assets": bool(request.asset_ids),
        "selected_asset_count": len(request.asset_ids),
        "has_todo": bool(request.todo_id),
        "session_context_preview": compact_text(context.session_context, 180),
        "task_state_preview": compact_text(context.task_state_context, 180),
        "knowledge_scope_preview": compact_text(context.evidence_context, 220),
    }


def choose_live_tool(request: TurnScopedRequest, context: BuildContextResponse) -> ToolPlannerDecision:
    if not settings.live_tools_enabled:
        return ToolPlannerDecision(None, "disabled", "live tools are disabled")
    if settings.llm_tool_planner_enabled and settings.llm_provider == "deepseek" and settings.llm_api_key:
        try:
            route = llm_select_live_tool(request, context)
            if route is None:
                return ToolPlannerDecision(None, "llm_tool_planner", "LLM planner selected local_project_rag")
            return ToolPlannerDecision(route, route.planner_mode, route.reason)
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            logger.warning("llm_tool_planner_failed error=%s", exc)
            fallback = select_live_tool(request.user_query)
            if fallback is not None:
                return ToolPlannerDecision(
                    fallback,
                    fallback.planner_mode,
                    fallback.reason,
                    fallback_reason=f"LLM planner failed; used rule fallback: {exc}",
                )
            return ToolPlannerDecision(
                None,
                "tool_router",
                "LLM planner failed and rule fallback did not select a live tool",
                fallback_reason=str(exc),
            )
    fallback = select_live_tool(request.user_query)
    if fallback is not None:
        return ToolPlannerDecision(fallback, fallback.planner_mode, fallback.reason)
    return ToolPlannerDecision(None, "tool_router", "rule router did not select a live tool")


def llm_select_live_tool(
    request: TurnScopedRequest,
    context: BuildContextResponse,
) -> LiveToolRoute | None:
    response = httpx.post(
        f"{settings.llm_api_base.rstrip('/')}/chat/completions",
        headers=llm_headers(),
        json={
            "model": settings.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是 Research Copilot 的工具规划器。你的唯一任务是决定是否调用工具，"
                        "不要回答用户问题。只能返回一个 JSON 对象，不要 Markdown。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "可用工具目录：\n"
                        f"{json.dumps(live_tool_catalog(), ensure_ascii=False)}\n\n"
                        "输出 JSON schema：\n"
                        "{"
                        '"use_tool": true|false, '
                        '"tool_name": "weather_lookup|public_web_search|local_project_rag", '
                        '"skill": "weather_qa|public_web_qa|project_research_qa", '
                        '"intent": "realtime_weather|public_web_lookup|local_project_research", '
                        '"confidence": 0.0, '
                        '"reason": "简短说明"'
                        "}\n\n"
                        "决策规则：\n"
                        "- 如果用户问天气事实，或问出游/穿衣/活动是否适合且需要天气事实，选择 weather_lookup。\n"
                        "- 对“今天/现在/当前/明天”等时效问题，不要用上下文里的旧天气记忆替代实时工具。\n"
                        "- 示例：“今天上海适合出游吗？”必须选择 weather_lookup，因为需要先查询天气事实。\n"
                        "- 如果用户问最新消息、官网、公开网络资料或通用公开事实，选择 public_web_search。\n"
                        "- 如果问题绑定本项目、上传资产、代码、论文库、TODO、会话记忆或刚才内容，选择 local_project_rag。\n"
                        "- 如果不需要实时/公开外部信息，也选择 local_project_rag。\n"
                        "- 不要因为问题包含“论文/项目/刚才/本项目”而选择公开搜索，除非用户明确要求联网查公开资料。\n\n"
                        f"用户问题：{request.user_query}\n\n"
                        "当前项目上下文只作为判断是否绑定本项目的信号，不可当作事实答案：\n"
                        f"{json.dumps(tool_planner_context_summary(request, context), ensure_ascii=False)}"
                    ),
                },
            ],
            "temperature": 0,
            "max_tokens": 300,
        },
        timeout=settings.llm_tool_planner_timeout_seconds,
    )
    response.raise_for_status()
    data = response.json()
    content = str(data["choices"][0]["message"]["content"]).strip()
    decision = json.loads(extract_json_object(content))
    return route_from_tool_planner_decision(decision)


def extract_json_object(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("LLM tool planner did not return a JSON object")
    return stripped[start : end + 1]


def route_from_tool_planner_decision(decision: dict[str, object]) -> LiveToolRoute | None:
    use_tool = planner_truthy(decision.get("use_tool", True))
    raw_tool_name = str(decision.get("tool_name") or "").strip()
    tool_name = normalize_planner_tool_name(raw_tool_name)
    if not use_tool or tool_name == "local_project_rag":
        return None
    catalog_by_tool = {
        str(item["tool_name"]): item
        for item in live_tool_catalog()
        if str(item["tool_name"]) != "local_project_rag"
    }
    if tool_name not in catalog_by_tool:
        raise ValueError(f"Unsupported planner tool: {raw_tool_name or tool_name}")
    tool_spec = catalog_by_tool[tool_name]
    confidence = clamp_confidence(decision.get("confidence", 0.6))
    reason = str(decision.get("reason") or tool_spec["description"]).strip()
    return LiveToolRoute(
        intent=str(tool_spec["intent"]),
        skill=str(tool_spec["skill"]),
        tool_name=tool_name,
        reason=reason,
        confidence=confidence,
        planner_mode="llm_tool_planner",
    )


def normalize_planner_tool_name(tool_name: str) -> str:
    aliases = {
        "": "local_project_rag",
        "none": "local_project_rag",
        "no_tool": "local_project_rag",
        "local": "local_project_rag",
        "local_rag": "local_project_rag",
        "project_rag": "local_project_rag",
        "weather": "weather_lookup",
        "weather_qa": "weather_lookup",
        "web_search": "public_web_search",
        "search": "public_web_search",
        "public_web": "public_web_search",
    }
    return aliases.get(tool_name.strip().lower(), tool_name.strip())


def planner_truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off", "否", "不"}
    return bool(value)


def clamp_confidence(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.6
    return max(0.0, min(1.0, number))


def llm_live_tool_answer(
    route: LiveToolRoute,
    request: TurnScopedRequest,
    result: LiveToolResult,
    retrieval: RetrieveResponse,
) -> str:
    evidence_block = "\n".join(
        f"[{item.label}] {item.title}\n{item.snippet}\nsource={item.source_path}"
        for item in retrieval.evidence_items
    )
    tool_payload = {
        "intent": route.intent,
        "skill": route.skill,
        "tool": route.tool_name,
        "tool_metadata": result.metadata,
        "tool_facts": result.answer,
        "evidence": [item.model_dump() for item in retrieval.evidence_items],
    }
    response = httpx.post(
        f"{settings.llm_api_base.rstrip('/')}/chat/completions",
        headers=llm_headers(),
        json={
            "model": settings.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是一个工具增强的 Research Copilot。工具已经完成事实查询，"
                        "你负责理解用户完整问题并基于工具结果推理作答。"
                        "不要把工具事实机械复述完就结束；如果用户询问建议、是否适合、风险、选择，"
                        "要给出明确判断、理由和注意事项。"
                        "只能使用工具结果和给定上下文，不要编造来源。引用来源时使用 [C1]。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"用户问题：{request.user_query}\n\n"
                        f"已选择：skill={route.skill}, tool={route.tool_name}\n\n"
                        f"工具结果 JSON：\n{json.dumps(tool_payload, ensure_ascii=False, default=str)}\n\n"
                        f"可引用来源：\n{evidence_block or '无'}\n\n"
                        "请用简洁中文回答用户完整问题。"
                    ),
                },
            ],
            "temperature": 0.2,
            "max_tokens": 700,
        },
        timeout=60.0,
    )
    response.raise_for_status()
    data = response.json()
    return str(data["choices"][0]["message"]["content"]).strip()










def persist_research_run(
    db: Session,
    *,
    project: Project,
    session: ChatSession,
    request: TurnScopedRequest,
    context: BuildContextResponse,
    plan: PlanTasksResponse,
    retrieval: RetrieveResponse,
    answer: AnswerResponse,
    memory: ConsolidateMemoryResponse,
    todo: Todo | None,
    trace_id: str,
) -> ResearchRun:
    run = ResearchRun(
        id=make_id("run"),
        project_id=project.id,
        session_id=session.id,
        todo_id=request.todo_id,
        sequence_id=request.sequence_id,
        query=request.user_query,
        status="completed",
        trace_id=trace_id,
        answer_text=answer.answer,
        context_payload=context.model_dump(),
        plan_payload=plan.model_dump(),
        retrieval_payload=retrieval.model_dump(),
        answer_payload=answer.model_dump(),
        memory_payload=memory.model_dump(),
    )
    db.add(run)
    session.last_sequence_id = request.sequence_id
    session.summary = compact_text(answer.answer, 160)
    if request.sequence_id == 1 and session.title == "新会话":
        session.title = compact_text(request.user_query, 48)
    if todo:
        todo.status = "done"
        todo.last_run_id = run.id
    touch_session(session)
    touch_project(project)
    db.commit()
    db.refresh(run)
    return run


def consolidate_memory(
    db: Session,
    request: ConsolidateMemoryRequest,
    *,
    todo: Todo | None = None,
) -> ConsolidateMemoryResponse:
    updates = consolidate_layered_memories(
        db,
        request.project_id,
        request.session_id,
        request.sequence_id,
        request.user_query,
        request.answer,
        [citation.label for citation in request.citations],
        todo_title=todo.title if todo else None,
    )
    return ConsolidateMemoryResponse(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        memory_updates=updates,
    )


def append_memory_updates_to_run(
    db: Session,
    project_id: str,
    session_id: str,
    sequence_id: int,
    updates: list[MemoryItem],
) -> None:
    if not updates:
        return
    run = db.scalar(
        select(ResearchRun).where(
            ResearchRun.project_id == project_id,
            ResearchRun.session_id == session_id,
            ResearchRun.sequence_id == sequence_id,
        )
    )
    if run is None:
        return
    current = ConsolidateMemoryResponse(**run.memory_payload)
    run.memory_payload = current.model_copy(
        update={"memory_updates": current.memory_updates + updates}
    ).model_dump()
    db.commit()


def run_long_term_memory_maintenance(project_id: str, session_id: str, sequence_id: int) -> None:
    db = SessionLocal()
    try:
        updates = consolidate_long_term_memories(db, project_id, session_id, sequence_id)
        append_memory_updates_to_run(db, project_id, session_id, sequence_id, updates)
        if updates:
            db.commit()
    except Exception as exc:  # pragma: no cover - background safety net
        db.rollback()
        logger.warning(
            "long_term_memory_maintenance_failed project_id=%s session_id=%s sequence_id=%s error=%s",
            project_id,
            session_id,
            sequence_id,
            exc,
        )
    finally:
        db.close()


def start_long_term_memory_maintenance(project_id: str, session_id: str, sequence_id: int) -> None:
    threading.Thread(
        #实际函数run_long_term_memory_maintenance
        target=run_long_term_memory_maintenance,
        args=(project_id, session_id, sequence_id),
        daemon=True,
    ).start()

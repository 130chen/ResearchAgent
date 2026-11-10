from __future__ import annotations

import ast
from io import BytesIO
import logging
import math
import re
import threading
import uuid
import json
from pathlib import Path
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.research_agent.rag.ingestion.asset_ingest import parse_uploaded_asset
from backend.research_agent.config import settings
from backend.research_agent.context.db import SessionLocal
from backend.research_agent.context.db_models import Asset, ChatSession, Project, ResearchRun, Todo, WorkingMemoryItem
from backend.research_agent.retrievers.live_tools import LiveToolResult
from backend.research_agent.memory.manager import (
    consolidate_layered_memories,
    consolidate_long_term_memories,
    list_layered_memories,
)
from backend.research_agent.context.models import (
    AnswerResponse,
    AssetCreate,
    AssetResponse,
    AssetUpdate,
    BuildContextResponse,
    ChatSessionCreate,
    ChatSessionResponse,
    ChatSessionUpdate,
    ConsolidateMemoryRequest,
    ConsolidateMemoryResponse,
    EvidenceItem,
    MemoryItem,
    MemoryRecordResponse,
    PlanTasksResponse,
    ProjectCreate,
    ProjectResponse,
    ProjectUpdate,
    ResumableUploadCompleteRequest,
    ResumableUploadInitRequest,
    ResumableUploadStatusResponse,
    ResearchRunDetailResponse,
    RetrieveResponse,
    TurnScopedRequest,
)
from backend.research_agent.memory.semantic_store import get_semantic_memory_store
from backend.research_agent.rag.ingestion import sync_asset_chunks
from backend.research_agent.rag.text import compact_text, utc_now
from backend.research_agent.rag.vector_store import get_vector_store


logger = logging.getLogger("uvicorn.error")


def make_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def slugify(text: str) -> str:
    normalized = re.sub(r"[^\w\u4e00-\u9fff]+", "-", text.strip().lower())
    return normalized.strip("-")[:48] or "chunk"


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


def asset_to_response(asset: Asset) -> AssetResponse:
    return AssetResponse.model_validate(asset)


def touch_session(session: ChatSession) -> None:
    session.updated_at = utc_now()


def touch_project(project: Project) -> None:
    project.updated_at = utc_now()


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


#把依赖上下文的问题改成独立问题

#给某些领域问题补充同义词、相关表达、技术词

#把具体问题抽象成更上层的问题，避免只搜到特别局部的词，帮助找更概括性的背景材料

#先生成一个“假想答案/假想文档”,再用这个假想文档去检索

#偏向关键词检索，提取更适合 BM25/jieba 的查询词


#基于用户原始问题生成多个查询版本

#把 QueryRewriteResponse 里的 variants 取出来，形成查询列表


#多个 query 检出来的结果可能重复，它会根据：chunk_idscorequery variant 权重合并去重，形成最终 evidence candidates。


def resolve_assets(db: Session) -> list[Asset]:
    return db.scalars(select(Asset).order_by(desc(Asset.updated_at))).all()

#拿这些 query 去检索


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


def append_agent_evidence(existing: list[EvidenceItem], new_items: list[EvidenceItem]) -> list[EvidenceItem]:
    updated = list(existing)
    for item in new_items:
        next_label = f"C{len(updated) + 1}"
        updated.append(item.model_copy(update={"label": next_label}))
    return updated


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

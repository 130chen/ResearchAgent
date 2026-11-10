"""Resumable asset upload business flow.

Orchestrates the upload lifecycle:

    init  -> validate request, create/resume upload metadata
    chunk -> validate chunk, write bytes, mark progress
    complete -> compose chunks, verify MD5, parse, create Asset

Persistence details live in :mod:`progress_store` and :mod:`chunk_storage`.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re

from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.assets.operations import asset_to_response, create_asset
from backend.research_agent.assets.upload.chunk_storage import LocalChunkStorage, MinioChunkStorage
from backend.research_agent.assets.upload.progress_store import (
    LocalUploadProgressStore,
    RedisUploadProgressStore,
)
from backend.research_agent.config import settings
from backend.research_agent.context.db_models import Asset
from backend.research_agent.context.models import (
    AssetCreate,
    ResumableUploadCompleteRequest,
    ResumableUploadInitRequest,
    ResumableUploadStatusResponse,
)
from backend.research_agent.rag.ingestion.asset_ingest import parse_uploaded_asset
from backend.research_agent.rag.text import utc_now


logger = logging.getLogger("uvicorn.error")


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


def normalize_file_md5(file_md5: str) -> str:
    normalized = file_md5.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{32}", normalized):
        raise ValueError("file_md5 must be a 32-character hexadecimal MD5")
    return normalized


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


async def resumable_upload_status(
    db: AsyncSession,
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
    asset = await db.get(Asset, meta.get("asset_id", "")) if meta.get("asset_id") else None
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


async def init_resumable_asset_upload(
    db: AsyncSession,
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
    return await resumable_upload_status(db, upload_id, store=store)


async def upload_resumable_asset_chunk(
    db: AsyncSession,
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
        return await resumable_upload_status(db, upload_id, store=store)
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
    return await resumable_upload_status(db, upload_id, store=store)


async def complete_resumable_asset_upload(
    db: AsyncSession,
    upload_id: str,
    payload: ResumableUploadCompleteRequest,
) -> ResumableUploadStatusResponse:
    upload_id = normalize_file_md5(upload_id)
    store = get_upload_progress_store()
    meta = store.get_meta(upload_id)
    if not meta:
        raise ValueError(f"Upload {upload_id} not found")
    if meta.get("status") == "finalized":
        return await resumable_upload_status(db, upload_id, store=store)
    status = await resumable_upload_status(db, upload_id, store=store)
    if status.missing_chunks:
        raise ValueError(f"Upload is incomplete; missing chunks: {status.missing_chunks[:10]}")
    storage = get_chunk_storage()
    final_key = meta.get("final_object_key") or storage.final_object_key(upload_id, meta["filename"])
    storage.compose_chunks(upload_id, int(meta["total_chunks"]), final_key)
    raw = storage.read_object(final_key)
    if hashlib.md5(raw).hexdigest() != upload_id:
        raise ValueError("Merged object MD5 does not match upload_id")
    parsed = parse_uploaded_asset(
        filename=meta["filename"],
        raw=raw,
        title=payload.title or meta.get("title") or None,
        asset_type=payload.asset_type or meta.get("asset_type") or None,
    )
    asset = await create_asset(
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
    return await resumable_upload_status(db, upload_id, store=store)

"""Resumable upload progress persistence.

Only responsible for *where upload progress lives*:

* upload metadata (filename, size, chunk size, status, asset id, ...)
* which chunk indexes have already been uploaded

Two backends are provided: Redis and the local filesystem.
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.research_agent.config import settings


def resumable_upload_meta_key(upload_id: str) -> str:
    return f"asset-upload:{upload_id}:meta"


def resumable_upload_bitmap_key(upload_id: str) -> str:
    return f"asset-upload:{upload_id}:chunks"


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

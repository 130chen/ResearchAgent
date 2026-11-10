"""Physical storage for resumable upload chunks.

Only responsible for *where chunk bytes live* and how they are merged:

* write an individual chunk
* compose all chunks into the final object
* read the final object back for parsing

Two backends are provided: MinIO and the local filesystem.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

from backend.research_agent.config import settings


def safe_object_name(filename: str) -> str:
    basename = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].strip() or "upload"
    return re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]+", "_", basename)[:180] or "upload"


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

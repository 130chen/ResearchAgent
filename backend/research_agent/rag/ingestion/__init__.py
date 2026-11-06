from __future__ import annotations

import logging
from time import perf_counter

from backend.research_agent.context.db_models import Asset
from backend.research_agent.rag.ingestion.processing import ChunkRecord, build_asset_chunks
from backend.research_agent.rag.vector_store import get_vector_store


logger = logging.getLogger("uvicorn.error")


def build_chunks(assets: list[Asset], asset_ids: list[str]) -> list[ChunkRecord]:
    allowed = {asset_id for asset_id in asset_ids if asset_id}
    selected_assets = [asset for asset in assets if not allowed or asset.id in allowed]
    chunks: list[ChunkRecord] = []
    for asset in selected_assets:
        #对每个asset调用build_asset_chunks进行分块
        chunks.extend(build_asset_chunks(asset))
    return chunks


def chunk_payloads(assets: list[Asset], asset_ids: list[str]) -> list[dict[str, str]]:
    return [
        {
            "asset_id": chunk.asset_id,
            "chunk_id": chunk.chunk_id,
            "title": chunk.title,
            "asset_type": chunk.asset_type,
            "content": chunk.content,
            "source_path": chunk.source_path,
            "chunk_level": chunk.chunk_level,
            "parent_id": chunk.parent_id,
            "section_path": chunk.section_path,
            "page_start": str(chunk.page_start),
            "page_end": str(chunk.page_end),
            "token_count": str(chunk.token_count),
        }
        for chunk in build_chunks(assets, asset_ids)
    ]


def sync_asset_chunks(assets: list[Asset], asset_ids: list[str]) -> int:
    payloads = chunk_payloads(assets, asset_ids)
    if payloads:
        started_at = perf_counter()
        get_vector_store().upsert_chunks(payloads)
        logger.info(
            "asset_chunk_sync_completed asset_ids=%s chunk_count=%s elapsed_ms=%.1f",
            ",".join(asset_ids),
            len(payloads),
            (perf_counter() - started_at) * 1000,
        )
    else:
        logger.info("asset_chunk_sync_skipped asset_ids=%s chunk_count=0", ",".join(asset_ids))
    return len(payloads)


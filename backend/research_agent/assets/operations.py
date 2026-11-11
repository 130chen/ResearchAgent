from __future__ import annotations

import asyncio

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.research_agent.context.db_models import Asset
from backend.research_agent.context.models import AssetCreate, AssetResponse, AssetUpdate
from backend.research_agent.rag.ingestion import sync_asset_chunks
from backend.research_agent.rag.vector_store import get_vector_store
from backend.research_agent.utils.ids import make_id


def asset_to_response(asset: Asset) -> AssetResponse:
    return AssetResponse.model_validate(asset)


async def list_assets(db: AsyncSession) -> list[AssetResponse]:
    assets = (await db.scalars(select(Asset).order_by(desc(Asset.updated_at)))).all()
    return [asset_to_response(asset) for asset in assets]

#资产入库
async def create_asset(db: AsyncSession, payload: AssetCreate) -> AssetResponse:
    asset = Asset(
        id=make_id("asset"),
        title=payload.title,
        asset_type=payload.asset_type,
        content=payload.content,
    )
    db.add(asset)
    await db.flush()
    #分块，向量化，存入Qdrant数据库
    await asyncio.to_thread(sync_asset_chunks, [asset], [asset.id])
    await db.commit()
    await db.refresh(asset)
    return asset_to_response(asset)


async def update_asset(db: AsyncSession, asset_id: str, payload: AssetUpdate) -> AssetResponse:
    asset = await db.get(Asset, asset_id)
    if asset is None:
        raise ValueError("Asset not found")
    for key, value in payload.model_dump(exclude_none=True).items():
        setattr(asset, key, value)
    await db.flush()
    await asyncio.to_thread(get_vector_store().delete_asset, asset.id)
    await asyncio.to_thread(sync_asset_chunks, [asset], [asset.id])
    await db.commit()
    await db.refresh(asset)
    return asset_to_response(asset)


async def delete_asset(db: AsyncSession, asset_id: str) -> None:
    asset = await db.get(Asset, asset_id)
    if asset is None:
        raise ValueError("Asset not found")
    await asyncio.to_thread(get_vector_store().delete_asset, asset.id)
    await db.delete(asset)
    await db.commit()


async def resolve_assets(db: AsyncSession) -> list[Asset]:
    return list((await db.scalars(select(Asset).order_by(desc(Asset.updated_at)))).all())

from __future__ import annotations

from typing import Any


def asset_list(*, db: Any, request: Any, context: Any, arguments: dict[str, object], tool_name: str) -> Any:
    del request, context, arguments
    from research_agent.actions import services as svc

    assets = svc.list_assets(db)
    lines = [f"- {asset.title} ({asset.asset_type}) id={asset.id}" for asset in assets[:20]]
    return svc.AgentToolObservation(
        tool_name=tool_name,
        summary=f"读取资产列表，共 {len(assets)} 条。",
        content="\n".join(lines) or "当前没有资产。",
        evidence_items=[],
        metadata={"count": len(assets)},
    )

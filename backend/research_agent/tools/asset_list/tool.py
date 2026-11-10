from __future__ import annotations

from pydantic import Field

from backend.research_agent.runtime.contracts import Tool, ToolContext, ToolInput, ToolResult


class AssetListInput(ToolInput):
    limit: int = Field(
        default=20,
        ge=1,
        le=100,
        description="最多返回多少条资产，默认 20。",
    )


class AssetListTool(Tool[AssetListInput]):
    name = "asset_list"
    description = "列出全局知识库资产，适用于用户询问有哪些资料、文档或资产。"
    input_model = AssetListInput
    read_only = True
    risk_level = "low"
    tags = ("asset", "inventory")
    intent = "asset_inventory"

    async def execute_async(self, ctx: ToolContext, args: AssetListInput) -> ToolResult:
        from backend.research_agent.assets.operations import list_assets

        assets = await list_assets(ctx.db)
        selected = assets[: args.limit]
        lines = [
            f"- {asset.title} ({asset.asset_type}) id={asset.id}"
            for asset in selected
        ]
        return ToolResult(
            tool_name=self.name,
            summary=f"读取资产列表，共 {len(assets)} 条，返回 {len(selected)} 条。",
            content="\n".join(lines) or "当前没有资产。",
            evidence_items=[],
            metadata={"count": len(assets), "returned": len(selected)},
        )

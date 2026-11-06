
from __future__ import annotations

import asyncio
from dotenv import load_dotenv
import os
import httpx2
from mcp.client.streamable_http import streamable_http_client
#mcp sdk 2.x
from mcp import Client

load_dotenv()
async def main() -> None:
    token = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")

    #MCP客户端放在HTTP客户端里面
    async with httpx2.AsyncClient(
        headers={
            "Authorization": f"Bearer {token}",
        }
    ) as http_client:
        transport=streamable_http_client(
            "https://api.githubcopilot.com/mcp/",
            http_client=http_client,
        )
        async with Client(transport) as client:
            result=await client.list_tools()
            for tool in result.tools:
                print(f"\n工具：{tool.name}")
                print(f"描述：{tool.description}")
                schema = tool.input_schema
                print(f"必填参数：{schema.get('required', [])}")
                print(f"所有参数：{list(schema.get('properties', {}))}")


if __name__ == "__main__":
    asyncio.run(main())

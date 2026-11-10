from __future__ import annotations

from functools import lru_cache

from backend.research_agent.runtime.registry import ToolRegistry
from backend.research_agent.tools.asset_list.tool import AssetListTool
from backend.research_agent.tools.calculator.tool import CalculatorTool
from backend.research_agent.tools.local_rag_search.tool import LocalRagSearchTool
from backend.research_agent.tools.memory_read.tool import MemoryReadTool
from backend.research_agent.tools.memory_write.tool import MemoryWriteTool
from backend.research_agent.tools.public_web_search.tool import PublicWebSearchTool
from backend.research_agent.tools.read_file.tool import ReadFileTool
from backend.research_agent.tools.todo_create.tool import TodoCreateTool
from backend.research_agent.tools.todo_list.tool import TodoListTool
from backend.research_agent.tools.weather_lookup.tool import WeatherLookupTool


def build_tool_registry() -> ToolRegistry:
    """Build a fresh registry with every agent tool.

    Tools are stateless, so the runtime can share one registry per process via
    get_tool_registry(). Tests use this function when they need an isolated
    instance.
    """

    registry = ToolRegistry()
    registry.register(AssetListTool())
    registry.register(CalculatorTool())
    registry.register(LocalRagSearchTool())
    registry.register(MemoryReadTool())
    registry.register(MemoryWriteTool())
    registry.register(PublicWebSearchTool())
    registry.register(ReadFileTool())
    registry.register(TodoCreateTool())
    registry.register(TodoListTool())
    registry.register(WeatherLookupTool())
    return registry


@lru_cache(maxsize=1)
def get_tool_registry() -> ToolRegistry:
    """Return the process-wide tool registry."""

    return build_tool_registry()
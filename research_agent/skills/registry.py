from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Callable


Handler = Callable[..., Any]


class LazyRegistry:
    """Discover skill manifests eagerly and load handlers only when called."""

    def __init__(self, skills_dir: Path | None = None) -> None:
        self.skills_dir = skills_dir or Path(__file__).parent
        self._manifests: dict[str, dict[str, Any]] = {}
        self._tools: dict[str, dict[str, Any]] = {}
        self._handlers: dict[str, Handler] = {}
        self._discovered = False

    def discover(self) -> None:
        if self._discovered:
            return
        self._manifests.clear()
        self._tools.clear()
        for manifest_path in sorted(self.skills_dir.glob("*/skill.json")):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            name = str(manifest["name"])
            self._manifests[name] = manifest
            for tool in manifest.get("tools", []):
                tool_spec = dict(tool)
                tool_spec["skill"] = name
                self._tools[str(tool_spec["name"])] = tool_spec
        self._discovered = True

    def skills(self) -> list[dict[str, Any]]:
        self.discover()
        return list(self._manifests.values())

    def tools(self) -> list[dict[str, Any]]:
        self.discover()
        return list(self._tools.values())

    def tool(self, name: str) -> dict[str, Any]:
        self.discover()
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ValueError(f"Unsupported agent action: {name}") from exc

    def load_handler(self, handler_path: str) -> Handler:
        if handler_path in self._handlers:
            return self._handlers[handler_path]
        module_name, _, function_name = handler_path.partition(":")
        if not module_name or not function_name:
            raise ValueError(f"Invalid skill handler path: {handler_path}")
        module = importlib.import_module(module_name)
        handler = getattr(module, function_name)
        self._handlers[handler_path] = handler
        return handler

    def execute_tool(
        self,
        name: str,
        *,
        db: Any,
        request: Any,
        context: Any,
        arguments: dict[str, object],
    ) -> Any:
        tool = self.tool(name)
        handler = self.load_handler(str(tool["handler"]))
        return handler(db=db, request=request, context=context, arguments=arguments, tool_name=name)


_REGISTRY: LazyRegistry | None = None


def get_skill_registry() -> LazyRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = LazyRegistry()
    return _REGISTRY

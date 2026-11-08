from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class SkillRegistry:
    """Discover skill manifests.

    A skill is a capability bundle: metadata plus a list of tool names.
    Tool definitions live in backend/research_agent/tools/<tool_name>/tool.py.
    """

    def __init__(self, skills_dir: Path | None = None) -> None:
        self.skills_dir = skills_dir or Path(__file__).parent
        self._manifests: dict[str, dict[str, Any]] = {}
        self._discovered = False

    def discover(self) -> None:
        if self._discovered:
            return
        self._manifests.clear()
        for manifest_path in sorted(self.skills_dir.glob("*/SKILL.md")):
            content = manifest_path.read_text(encoding="utf-8")
            if not content.startswith("---"):
                raise ValueError(f"Skill file is missing YAML frontmatter: {manifest_path}")
            parts = content.split("---", 2)
            if len(parts) < 3:
                raise ValueError(f"Skill file has unterminated YAML frontmatter: {manifest_path}")
            manifest = yaml.safe_load(parts[1]) or {}
            if not isinstance(manifest, dict) or not manifest.get("name"):
                raise ValueError(f"Skill file has invalid YAML metadata: {manifest_path}")
            self._manifests[str(manifest["name"])] = manifest
        self._discovered = True

    def skills(self) -> list[dict[str, Any]]:
        self.discover()
        return list(self._manifests.values())

    def skill(self, name: str) -> dict[str, Any]:
        self.discover()
        try:
            return self._manifests[name]
        except KeyError as exc:
            raise ValueError(f"Unknown skill: {name}") from exc

    def tool_names(self, name: str) -> tuple[str, ...]:
        return tuple(str(item) for item in self.skill(name).get("tools", []))


_REGISTRY: SkillRegistry | None = None


def get_skill_registry() -> SkillRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = SkillRegistry()
    return _REGISTRY

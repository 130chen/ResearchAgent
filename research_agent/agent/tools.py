from __future__ import annotations

from typing import Any

from research_agent.agent.schemas import AgentDecision, AgentToolSpec, ResearchSkillSpec
from research_agent.skills import get_skill_registry


_RESEARCH_SKILL_REGISTRY: dict[str, ResearchSkillSpec] = {}
_AGENT_TOOL_REGISTRY: dict[str, AgentToolSpec] = {}


def register_research_skill(spec: ResearchSkillSpec) -> ResearchSkillSpec:
    _RESEARCH_SKILL_REGISTRY[spec.name] = spec
    return spec


def register_agent_tool(spec: AgentToolSpec) -> AgentToolSpec:
    _AGENT_TOOL_REGISTRY[spec.name] = spec
    return spec


def ensure_research_tool_registry() -> None:
    if _RESEARCH_SKILL_REGISTRY and _AGENT_TOOL_REGISTRY:
        return
    _RESEARCH_SKILL_REGISTRY.clear()
    _AGENT_TOOL_REGISTRY.clear()
    registry = get_skill_registry()
    for manifest in registry.skills():
        tools = manifest.get("tools") or []
        register_research_skill(
            ResearchSkillSpec(
                name=str(manifest["name"]),
                title=str(manifest.get("title") or manifest["name"]),
                description=str(manifest.get("description") or ""),
                tool_names=tuple(str(tool["name"]) for tool in tools if isinstance(tool, dict) and tool.get("name")),
                tags=tuple(str(tag) for tag in manifest.get("tags", [])),
            )
        )
    for tool in registry.tools():
        register_agent_tool(
            AgentToolSpec(
                name=str(tool["name"]),
                skill=str(tool["skill"]),
                intent=str(tool.get("intent") or ""),
                description=str(tool.get("description") or ""),
                input_schema=dict(tool.get("input_schema") or {}),
                read_only=bool(tool.get("read_only", True)),
                risk_level=str(tool.get("risk_level") or "low"),
                tags=tuple(str(tag) for tag in tool.get("tags", [])),
            )
        )


def research_skill_registry() -> dict[str, ResearchSkillSpec]:
    ensure_research_tool_registry()
    return dict(_RESEARCH_SKILL_REGISTRY)


def agent_tool_registry() -> dict[str, AgentToolSpec]:
    ensure_research_tool_registry()
    return dict(_AGENT_TOOL_REGISTRY)


def list_research_skills_payload() -> list[dict[str, object]]:
    return [
        {
            "name": skill.name,
            "title": skill.title,
            "description": skill.description,
            "tool_names": list(skill.tool_names),
            "tags": list(skill.tags),
        }
        for skill in research_skill_registry().values()
    ]


def agent_tool_spec_payload(tool: AgentToolSpec) -> dict[str, object]:
    return {
        "name": tool.name,
        "skill": tool.skill,
        "intent": tool.intent,
        "description": tool.description,
        "input_schema": tool.input_schema,
        "read_only": tool.read_only,
        "risk_level": tool.risk_level,
        "tags": list(tool.tags),
    }


def list_agent_tools_payload(*, read_only_only: bool = False) -> list[dict[str, object]]:
    return [
        agent_tool_spec_payload(tool)
        for tool in agent_tool_registry().values()
        if not read_only_only or tool.read_only
    ]


def skill_tool_registry_payload() -> dict[str, object]:
    return {
        "skills": list_research_skills_payload(),
        "tools": list_agent_tools_payload(),
    }


def agent_tool_catalog() -> list[AgentToolSpec]:
    return list(agent_tool_registry().values())


def agent_tool_catalog_payload() -> list[dict[str, object]]:
    return [agent_tool_spec_payload(tool) for tool in agent_tool_catalog()]


def execute_agent_tool(
    db: Any,
    request: Any,
    context: Any,
    decision: AgentDecision,
) -> Any:
    return get_skill_registry().execute_tool(
        decision.action,
        db=db,
        request=request,
        context=context,
        arguments=decision.arguments,
    )

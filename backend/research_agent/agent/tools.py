from __future__ import annotations

from typing import Any

from backend.research_agent.agent.schemas import (
    AgentDecision,
    AgentToolObservation,
    AgentToolSpec,
    ResearchSkillSpec,
)
from backend.research_agent.runtime.bootstrap import get_tool_registry
from backend.research_agent.runtime.contracts import ToolContext
from backend.research_agent.skills import get_skill_registry


_RESEARCH_SKILL_REGISTRY: dict[str, ResearchSkillSpec] = {}
_AGENT_TOOL_REGISTRY: dict[str, AgentToolSpec] = {}


def register_research_skill(spec: ResearchSkillSpec) -> ResearchSkillSpec:
    _RESEARCH_SKILL_REGISTRY[spec.name] = spec
    return spec


def register_agent_tool(spec: AgentToolSpec) -> AgentToolSpec:
    _AGENT_TOOL_REGISTRY[spec.name] = spec
    return spec


def reset_agent_tool_registry() -> None:
    """Force the next ensure_research_tool_registry() call to rebuild.

    Needed after MCP tools register at startup: the catalog cache is
    built once and would otherwise freeze without them if anything read
    it earlier.
    """
    _RESEARCH_SKILL_REGISTRY.clear()
    _AGENT_TOOL_REGISTRY.clear()


def ensure_research_tool_registry() -> None:
    """Build the agent-facing catalog from the typed runtime registry.

    Tool metadata and input schemas come from the Tool classes and their
    Pydantic models. Skill manifests are only responsible for grouping tools.
    """

    if _RESEARCH_SKILL_REGISTRY and _AGENT_TOOL_REGISTRY:
        return
    _RESEARCH_SKILL_REGISTRY.clear()
    _AGENT_TOOL_REGISTRY.clear()
    skill_registry = get_skill_registry()
    tools_by_name = {tool.name: tool for tool in get_tool_registry().list_tools()}

    tool_to_skill: dict[str, str] = {}
    for manifest in skill_registry.skills():
        skill_name = str(manifest["name"])
        tool_names = tuple(str(item) for item in manifest.get("tools", []))
        missing = [name for name in tool_names if name not in tools_by_name]
        if missing:
            raise ValueError(f"Skill {skill_name} references unknown tools: {missing}")
        for tool_name in tool_names:
            owner = tool_to_skill.get(tool_name)
            if owner is not None and owner != skill_name:
                raise ValueError(
                    f"Tool {tool_name} is claimed by both {owner} and {skill_name}"
                )
            tool_to_skill[tool_name] = skill_name
        register_research_skill(
            ResearchSkillSpec(
                name=skill_name,
                title=str(manifest.get("title") or skill_name),
                description=str(manifest.get("description") or ""),
                tool_names=tool_names,
                tags=tuple(str(tag) for tag in manifest.get("tags", [])),
            )
        )

    for name, tool in tools_by_name.items():
        register_agent_tool(
            AgentToolSpec(
                name=name,
                skill=tool_to_skill.get(name, ""),
                intent=tool.intent,
                description=tool.description,
                input_schema=tool.input_schema(),
                read_only=tool.read_only,
                risk_level=tool.risk_level,
                tags=tool.tags,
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


async def execute_agent_tool(
    db: Any,
    request: Any,
    context: Any,
    decision: AgentDecision,
) -> AgentToolObservation:
    """Execute one text-JSON agent action through the typed runtime registry."""

    result = await get_tool_registry().execute(
        decision.action,
        ToolContext(db=db, request=request, build_context=context),
        decision.arguments,
    )
    return AgentToolObservation(
        tool_name=result.tool_name,
        summary=result.summary,
        content=result.content,
        evidence_items=result.evidence_items,
        metadata=result.metadata,
    )

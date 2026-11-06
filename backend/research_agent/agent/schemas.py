from __future__ import annotations

from dataclasses import dataclass

from backend.research_agent.context.models import EvidenceItem


@dataclass(frozen=True)
class AgentToolSpec:
    name: str
    description: str
    input_schema: dict[str, object]
    skill: str = "general_research"
    intent: str = ""
    read_only: bool = True
    risk_level: str = "low"
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResearchSkillSpec:
    name: str
    title: str
    description: str
    tool_names: tuple[str, ...]
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentDecision:
    thought: str
    action: str
    arguments: dict[str, object]


@dataclass
class AgentToolObservation:
    tool_name: str
    summary: str
    content: str
    evidence_items: list[EvidenceItem]
    metadata: dict[str, object]

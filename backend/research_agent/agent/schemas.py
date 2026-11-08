from __future__ import annotations

from dataclasses import dataclass

from backend.research_agent.context.models import EvidenceItem


@dataclass
class AgentToolObservation:
    tool_name: str
    summary: str
    content: str
    evidence_items: list[EvidenceItem]
    metadata: dict[str, object]

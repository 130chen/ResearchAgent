from __future__ import annotations

from typing import Annotated

from pydantic import Field, StringConstraints

from backend.research_agent.runtime.contracts import Tool, ToolContext, ToolInput, ToolResult


Expression = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=200),
]


class CalculatorInput(ToolInput):
    expression: Expression = Field(
        description="算术表达式，支持 + - * / // % ** 和括号，例如 (12 + 8) / 4。",
    )


class CalculatorTool(Tool[CalculatorInput]):
    name = "calculator"
    description = "计算简单算术表达式，支持 + - * / // % ** 和括号。"
    input_model = CalculatorInput
    read_only = True
    risk_level = "low"
    tags = ("calculation", "experiment")
    intent = "calculation"

    def execute(self, ctx: ToolContext, args: CalculatorInput) -> ToolResult:
        from backend.research_agent.actions import services as svc

        value = svc.safe_calculate(args.expression)
        return ToolResult(
            tool_name=self.name,
            summary=f"计算表达式：{args.expression}",
            content=f"{args.expression} = {value}",
            evidence_items=[],
            metadata={"expression": args.expression, "value": value},
        )

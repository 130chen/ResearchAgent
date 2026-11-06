from __future__ import annotations

from typing import Any


class ToolError(Exception):
    code = "tool_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "details": self.details,
        }
class UnknownToolError(ToolError):
    code = "unknown_tool"

    def __init__(self, tool_name: str) -> None:
        super().__init__(
            f"Unknown tool: {tool_name}",
            details={"tool_name": tool_name},
        )


class ToolInputError(ToolError):
    code = "invalid_arguments"

    def __init__(
        self,
        tool_name: str,
        errors: list[dict[str, Any]],
        raw_arguments: dict[str, Any],
    ) -> None:
        super().__init__(
            f"Invalid arguments for tool: {tool_name}",
            details={
                "tool_name": tool_name,
                "errors": errors,
                "raw_arguments": raw_arguments,
            },
        )


class ToolExecutionError(ToolError):
    code = "execution_failed"

    def __init__(self, tool_name: str, error: BaseException) -> None:
        super().__init__(
            f"Tool execution failed: {tool_name}",
            details={
                "tool_name": tool_name,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )


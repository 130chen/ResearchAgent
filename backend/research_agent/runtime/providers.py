from __future__ import annotations

import json
from typing import Any, Protocol

import httpx

from backend.research_agent.runtime.contracts import Tool
from backend.research_agent.runtime.models import AssistantTurn, ToolCall

#适配层
class ChatProvider(Protocol):
    def to_tools(self, tools: list[Tool[Any]]) -> list[dict[str, Any]]: ...

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AssistantTurn: ...

    def assistant_message(self, turn: AssistantTurn) -> dict[str, Any]: ...

    def tool_message(self, tool_call_id: str, content: str) -> dict[str, Any]: ...


class OpenAICompatibleProvider:
    def __init__(
        self,
        *,
        api_base: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens

    def to_tools(self, tools: list[Tool[Any]]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema(),
                },
            }
            for tool in tools
        ]

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AssistantTurn:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
            )
        response.raise_for_status()
        data = response.json()

        choices = data.get("choices") or []
        if not choices:
            raise ValueError("LLM response missing choices")

        choice = choices[0]
        message = choice.get("message") or {}

        tool_calls: list[ToolCall] = []
        for index, item in enumerate(message.get("tool_calls") or [], start=1):
            function = item.get("function") or {}
            name = str(function.get("name") or "")
            raw = function.get("arguments")
            parse_error: str | None = None

            if isinstance(raw, dict):
                arguments = dict(raw)
                raw_arguments = json.dumps(raw, ensure_ascii=False)
            else:
                raw_arguments = "" if raw is None else str(raw)
                try:
                    parsed = json.loads(raw_arguments) if raw_arguments.strip() else {}
                except json.JSONDecodeError as exc:
                    arguments = {}
                    parse_error = f"Invalid JSON arguments: {exc}"
                else:
                    if isinstance(parsed, dict):
                        arguments = parsed
                    else:
                        arguments = {}
                        parse_error = "Tool arguments must be a JSON object"

            if not name:
                parse_error = (
                    "Missing tool name"
                    if parse_error is None
                    else f"{parse_error}; missing tool name"
                )

            call_id = str(item.get("id") or f"call_{index}")
            item["id"] = call_id
            item["function"] = function
            function["arguments"] = raw_arguments

            tool_calls.append(
                ToolCall(
                    id=call_id,
                    name=name,
                    arguments=arguments,
                    raw_arguments=raw_arguments,
                    parse_error=parse_error,
                )
            )

        usage_raw = data.get("usage") or {}
        usage = {
            str(key): int(value)
            for key, value in usage_raw.items()
            if isinstance(value, (int, float))
        }

        return AssistantTurn(
            content=str(message.get("content") or ""),
            tool_calls=tool_calls,
            finish_reason=str(choice.get("finish_reason") or ""),
            usage=usage,
            raw_message=message,
        )

    def assistant_message(self, turn: AssistantTurn) -> dict[str, Any]:
        if turn.raw_message:
            message = dict(turn.raw_message)
            message["role"] = "assistant"
            return message

        message: dict[str, Any] = {
            "role": "assistant",
            "content": turn.content or None,
        }
        if turn.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.raw_arguments or "{}",
                    },
                }
                for call in turn.tool_calls
            ]
        return message

    def tool_message(self, tool_call_id: str, content: str) -> dict[str, Any]:
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        }
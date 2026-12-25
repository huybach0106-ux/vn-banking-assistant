"""A tiny tool registry: pydantic argument models -> JSON schema, validation and execution."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError


def _strip_titles(schema: Any) -> Any:
    """Drop pydantic's auto-generated `title` keys to keep prompts short."""
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_strip_titles(v) for v in schema]
    return schema


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[BaseModel], dict[str, Any]]
    sensitive: bool = False  # sensitive actions require an explicit confirmation argument

    def schema(self) -> dict[str, Any]:
        params = _strip_titles(self.args_model.model_json_schema())
        params.pop("description", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": params},
        }


@dataclass
class ToolResult:
    name: str
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_json(self) -> str:
        payload: dict[str, Any] = {"name": self.name}
        if self.ok:
            payload["content"] = self.data
        else:
            payload["error"] = self.error
        return json.dumps(payload, ensure_ascii=False)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any] | None) -> ToolResult:
        if name not in self._tools:
            return ToolResult(name, False, error=f"Công cụ '{name}' không tồn tại.")
        tool = self._tools[name]
        try:
            args = tool.args_model.model_validate(arguments or {})
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}" for e in exc.errors()
            )
            return ToolResult(name, False, error=f"Tham số không hợp lệ – {problems}")
        try:
            return ToolResult(name, True, data=tool.fn(args))
        except ToolError as exc:
            return ToolResult(name, False, error=str(exc))


class ToolError(Exception):
    """Business-rule error raised by a tool (returned to the model, not crashed)."""

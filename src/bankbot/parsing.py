"""Robust parsing of Hermes-style `<tool_call>` blocks from model output."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any

_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParseResult:
    calls: list[ToolCall]
    errors: list[str]

    @property
    def has_calls(self) -> bool:
        return bool(self.calls) or bool(self.errors)


def _loads(blob: str) -> Any:
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        # Some datasets/models emit Python-style dicts with single quotes.
        return ast.literal_eval(blob)


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def parse_tool_calls(text: str) -> ParseResult:
    calls, errors = [], []
    for blob in _CALL_RE.findall(strip_think(text)):
        blob = blob.strip()
        if not blob:
            continue
        try:
            obj = _loads(blob)
            if not isinstance(obj, dict) or "name" not in obj:
                raise ValueError("missing 'name'")
            args = obj.get("arguments", {}) or {}
            if isinstance(args, str):
                args = _loads(args) if args.strip() else {}
            if not isinstance(args, dict):
                raise ValueError("'arguments' must be an object")
            calls.append(ToolCall(str(obj["name"]), args))
        except (ValueError, SyntaxError, TypeError) as exc:
            errors.append(f"Không đọc được tool_call: {exc}")
    return ParseResult(calls, errors)


def strip_tool_calls(text: str) -> str:
    return _CALL_RE.sub("", strip_think(text)).strip()

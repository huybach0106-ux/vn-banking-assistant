"""Tool-calling agent loop: generate -> parse <tool_call> -> execute -> feed back -> answer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .guardrails import (
    INJECTION_REPLY,
    SECRET_WARNING,
    inspect,
    is_explicit_confirmation,
)
from .llm import ChatLLM
from .parsing import ToolCall, parse_tool_calls, strip_tool_calls
from .prompts import build_system_prompt, format_tool_responses
from .tools.registry import ToolRegistry, ToolResult

FALLBACK_ANSWER = "Xin lỗi, tôi chưa xử lý được yêu cầu này. Anh/chị vui lòng thử lại hoặc liên hệ tổng đài."


@dataclass
class Step:
    call: ToolCall
    result: ToolResult
    gated: bool = False  # True if the confirmation gate overrode the model


@dataclass
class AgentResponse:
    answer: str
    steps: list[Step] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)
    stopped_reason: str = "answer"  # answer | max_steps | guardrail
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def trace(self) -> list[dict[str, Any]]:
        return [
            {
                "tool": s.call.name,
                "arguments": s.call.arguments,
                "ok": s.result.ok,
                "error": s.result.error,
                "gated": s.gated,
            }
            for s in self.steps
        ]


class BankingAgent:
    def __init__(self, llm: ChatLLM, registry: ToolRegistry, max_steps: int = 4, use_guardrails: bool = True):
        self.llm = llm
        self.registry = registry
        self.max_steps = max_steps
        self.use_guardrails = use_guardrails
        self.system_prompt = build_system_prompt(registry.schemas())

    # ------------------------------------------------------------------ helpers
    def _gate(self, call: ToolCall, last_user: str) -> tuple[ToolCall, bool]:
        """Server-side confirmation gate: the model alone cannot confirm a sensitive action."""
        if call.name in self.registry and self.registry.get(call.name).sensitive:
            if call.arguments.get("xac_nhan") is True and not is_explicit_confirmation(last_user):
                return ToolCall(call.name, {**call.arguments, "xac_nhan": False}), True
        return call, False

    # ------------------------------------------------------------------ main loop
    def run(self, user_message: str, history: list[dict[str, str]] | None = None) -> AgentResponse:
        t0 = time.perf_counter()
        history = list(history or [])

        if self.use_guardrails:
            report = inspect(user_message)
            if report.injection:
                msgs = history + [
                    {"role": "user", "content": user_message},
                    {"role": "assistant", "content": INJECTION_REPLY},
                ]
                return AgentResponse(INJECTION_REPLY, [], msgs, "guardrail", time.perf_counter() - t0)

        messages = [{"role": "system", "content": self.system_prompt}, *history,
                    {"role": "user", "content": user_message}]
        resp = AgentResponse(answer="")

        for _ in range(self.max_steps):
            out = self.llm.chat(messages)
            resp.prompt_tokens += out.prompt_tokens
            resp.completion_tokens += out.completion_tokens
            parsed = parse_tool_calls(out.text)

            if not parsed.has_calls:
                resp.answer = strip_tool_calls(out.text) or FALLBACK_ANSWER
                messages.append({"role": "assistant", "content": out.text})
                break

            messages.append({"role": "assistant", "content": out.text})
            results: list[str] = [
                ToolResult("parser", False, error=e).to_json() for e in parsed.errors
            ]
            for call in parsed.calls:
                call, gated = self._gate(call, user_message) if self.use_guardrails else (call, False)
                result = self.registry.execute(call.name, call.arguments)
                resp.steps.append(Step(call, result, gated))
                results.append(result.to_json())
            messages.append({"role": "user", "content": format_tool_responses(results)})
        else:
            resp.answer = FALLBACK_ANSWER
            resp.stopped_reason = "max_steps"

        if self.use_guardrails and inspect(user_message).shared_secret:
            resp.answer = f"{SECRET_WARNING}\n\n{resp.answer}"

        resp.messages = messages[1:]  # drop system prompt; caller stores this as history
        resp.latency_s = time.perf_counter() - t0
        return resp

"""LLM clients: any OpenAI-compatible endpoint (vLLM, Groq, OpenAI, Ollama) plus a test double."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMOutput:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatLLM(Protocol):
    def chat(self, messages: list[dict[str, str]]) -> LLMOutput: ...


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.0, max_tokens: int = 512):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def chat(self, messages: list[dict[str, str]]) -> LLMOutput:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        usage = resp.usage
        return LLMOutput(
            text=resp.choices[0].message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )


class ScriptedLLM:
    """Deterministic stand-in for tests and demos without a GPU.

    Pass a list of replies (returned in order) or a function of the message list.
    """

    def __init__(self, replies: list[str] | Callable[[list[dict[str, str]]], str]):
        self._replies = replies
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> LLMOutput:
        self.calls.append([dict(m) for m in messages])
        if callable(self._replies):
            return LLMOutput(self._replies(messages))
        if not self._replies:
            raise RuntimeError("ScriptedLLM ran out of replies")
        return LLMOutput(self._replies.pop(0))

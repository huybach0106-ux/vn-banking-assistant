"""Build a ready-to-use agent from settings."""

from __future__ import annotations

from .agent import BankingAgent
from .config import Settings, get_settings
from .llm import ChatLLM, OpenAICompatibleLLM
from .rag import build_retriever, load_kb
from .tools import ToolRegistry, build_registry


def build_tool_registry(settings: Settings | None = None) -> ToolRegistry:
    s = settings or get_settings()
    retriever = build_retriever(load_kb(s.kb_dir), s.retriever, s.dense_model)
    return build_registry(retriever, top_k=s.top_k)


def build_agent(settings: Settings | None = None, llm: ChatLLM | None = None) -> BankingAgent:
    s = settings or get_settings()
    llm = llm or OpenAICompatibleLLM(s.llm_base_url, s.llm_api_key, s.llm_model, s.temperature, s.max_tokens)
    return BankingAgent(llm, build_tool_registry(s), max_steps=s.max_steps)

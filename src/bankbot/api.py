"""FastAPI service. Run: uvicorn bankbot.api:app --port 8080"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import OrderedDict
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .agent import BankingAgent
from .factory import build_agent
from .guardrails import mask_pii

logger = logging.getLogger("bankbot")
logging.basicConfig(level=logging.INFO, format="%(message)s")

MAX_SESSIONS = 1_000
MAX_HISTORY_MESSAGES = 30


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2_000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    trace: list[dict]
    stopped_reason: str
    latency_ms: float


class SessionStore:
    """In-memory LRU session store. Swap for Redis in production."""

    def __init__(self, max_sessions: int = MAX_SESSIONS):
        self._data: OrderedDict[str, list[dict[str, str]]] = OrderedDict()
        self.max_sessions = max_sessions

    def get(self, sid: str) -> list[dict[str, str]]:
        hist = self._data.get(sid, [])
        if sid in self._data:
            self._data.move_to_end(sid)
        return hist

    def put(self, sid: str, history: list[dict[str, str]]) -> None:
        self._data[sid] = history[-MAX_HISTORY_MESSAGES:]
        self._data.move_to_end(sid)
        while len(self._data) > self.max_sessions:
            self._data.popitem(last=False)


app = FastAPI(title="Vietnamese Banking Assistant (demo)", version=__version__)
sessions = SessionStore()


@lru_cache(maxsize=1)
def get_agent() -> BankingAgent:
    return build_agent()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/tools")
def tools(agent: BankingAgent = Depends(get_agent)) -> list[dict]:
    return agent.registry.schemas()


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, agent: BankingAgent = Depends(get_agent)) -> ChatResponse:
    sid = req.session_id or uuid.uuid4().hex
    t0 = time.perf_counter()
    try:
        result = agent.run(req.message, sessions.get(sid))
    except Exception as exc:  # LLM endpoint down, timeout, ...
        logger.exception("agent failure")
        raise HTTPException(status_code=502, detail="LLM backend unavailable") from exc
    sessions.put(sid, result.messages)
    latency_ms = (time.perf_counter() - t0) * 1000

    # Structured, PII-masked audit log.
    masked_msg, pii = mask_pii(req.message)
    logger.info(
        json.dumps(
            {
                "session": sid[:8],
                "user": masked_msg,
                "pii": pii,
                "tools": [s["tool"] for s in result.trace()],
                "stopped": result.stopped_reason,
                "latency_ms": round(latency_ms, 1),
            },
            ensure_ascii=False,
        )
    )
    return ChatResponse(
        session_id=sid,
        answer=result.answer,
        trace=result.trace(),
        stopped_reason=result.stopped_reason,
        latency_ms=round(latency_ms, 1),
    )

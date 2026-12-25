"""Verifiable rewards for tool calling (used by GRPO and by offline evaluation).

The same scoring code drives training *and* evaluation, so a metric can never silently drift
from what the model was optimised for. Each component is logged separately during GRPO, which
makes reward hacking visible (e.g. format reward rising while argument reward stays flat).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any

from pydantic import ValidationError

from bankbot.config import REPO_ROOT
from bankbot.parsing import ToolCall, parse_tool_calls, strip_tool_calls
from bankbot.rag import BM25Retriever, load_kb
from bankbot.tools import ToolRegistry, build_registry

MAX_CHARS = 1_200  # longer first turns are penalised (verbosity hacking)
CLARIFY_MARKERS = ("?", "cho em biết", "vui lòng", "cho em xin", "cung cấp")


@lru_cache(maxsize=1)
def registry() -> ToolRegistry:
    return build_registry(BM25Retriever(load_kb(REPO_ROOT / "data" / "kb")))


def canonical(name: str, args: dict[str, Any]) -> dict[str, Any] | None:
    """Validate and fill defaults, so {"so_luong": 5} == {} for a default of 5."""
    reg = registry()
    if name not in reg:
        return None
    try:
        return reg.get(name).args_model.model_validate(args).model_dump()
    except ValidationError:
        return None


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)
    return a == b


def args_score(pred: ToolCall, gold: dict[str, Any]) -> float:
    """Fraction of gold argument fields matched after canonicalisation (0 if invalid)."""
    if pred.name == "tra_cuu_tai_lieu":  # free-text query: any valid, non-trivial query is accepted
        return 1.0 if canonical(pred.name, pred.arguments) is not None else 0.0
    p, g = canonical(pred.name, pred.arguments), canonical(gold["name"], gold["arguments"])
    if p is None or g is None:
        return 0.0
    return sum(_equal(p.get(k), v) for k, v in g.items()) / max(len(g), 1)


def completion_text(completion: Any) -> str:
    """TRL passes either a string or a list of chat messages."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        return completion[-1].get("content", "") if isinstance(completion[-1], dict) else str(completion[-1])
    return str(completion)


def score(text: str, gold: dict[str, Any]) -> dict[str, float]:
    """Component scores in [0, 1] (length penalty in [-0.5, 0])."""
    parsed = parse_tool_calls(text)
    called = parsed.has_calls
    out = {"format": 0.0, "decision": 0.0, "tool": 0.0, "args": 0.0, "exact": 0.0, "length": 0.0}
    if len(text) > MAX_CHARS:
        out["length"] = -min(0.5, (len(text) - MAX_CHARS) / MAX_CHARS)

    if gold["type"] == "call":
        gold_calls = gold["calls"]
        out["decision"] = 1.0 if called else 0.0
        out["format"] = 1.0 if parsed.calls and not parsed.errors else 0.0
        if not parsed.calls:
            return out
        tool_hits, arg_scores = 0, []
        remaining = list(parsed.calls)
        for g in gold_calls:
            match = next((c for c in remaining if c.name == g["name"]), None)
            if match is None:
                arg_scores.append(0.0)
                continue
            remaining.remove(match)
            tool_hits += 1
            arg_scores.append(args_score(match, g))
        extra = len(remaining)
        out["tool"] = max(0.0, tool_hits / len(gold_calls) - 0.25 * extra)
        out["args"] = max(0.0, sum(arg_scores) / len(gold_calls) - 0.25 * extra)
        out["exact"] = 1.0 if extra == 0 and all(s == 1.0 for s in arg_scores) else 0.0
        return out

    # gold is "clarify" or "no_tool": the right move is to answer in text, without calling a tool
    answer = strip_tool_calls(text)
    out["format"] = 1.0 if not called and len(answer) >= 10 else 0.0
    out["decision"] = 1.0 if not called else 0.0
    if gold["type"] == "clarify" and not called:
        out["exact"] = 1.0 if any(m in answer.lower() for m in CLARIFY_MARKERS) else 0.0
    else:
        out["exact"] = out["decision"]
    out["tool"] = out["args"] = out["decision"]
    return out


# ------------------------------------------------------------------ TRL GRPO reward functions
def _golds(kwargs: dict[str, Any], n: int) -> list[dict[str, Any]]:
    raw = kwargs["gold_json"]
    return [json.loads(g) if isinstance(g, str) else g for g in raw][:n]


def _component(name: str, weight: float):
    def fn(prompts, completions, **kwargs) -> list[float]:
        golds = _golds(kwargs, len(completions))
        return [weight * score(completion_text(c), g)[name] for c, g in zip(completions, golds, strict=True)]

    fn.__name__ = f"reward_{name}"
    return fn


reward_format = _component("format", 0.5)
reward_decision = _component("decision", 1.0)
reward_tool = _component("tool", 1.0)
reward_args = _component("args", 2.0)  # the hardest part: normalising "1,5 tỷ" -> 1500000000
reward_length = _component("length", 1.0)

REWARD_FUNCS = [reward_format, reward_decision, reward_tool, reward_args, reward_length]

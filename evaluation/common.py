"""Shared helpers for evaluation scripts."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from bankbot.config import REPO_ROOT, get_settings
from bankbot.llm import OpenAICompatibleLLM

GENERATED = REPO_ROOT / "data" / "generated"
RESULTS = REPO_ROOT / "results"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved -> {path}")


def add_llm_args(ap: argparse.ArgumentParser) -> None:
    s = get_settings()
    ap.add_argument("--base_url", default=s.llm_base_url)
    ap.add_argument("--api_key", default=s.llm_api_key)
    ap.add_argument("--model", default=s.llm_model)
    ap.add_argument("--name", default=None, help="label for this run in results/ (default: model name)")
    ap.add_argument("--limit", type=int, default=None)


def make_llm(a: argparse.Namespace, max_tokens: int = 512) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(a.base_url, a.api_key, a.model, temperature=0.0, max_tokens=max_tokens)


def run_name(a: argparse.Namespace) -> str:
    return re.sub(r"[^\w.-]+", "_", a.name or a.model)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    idx = min(len(v) - 1, max(0, round(q / 100 * (len(v) - 1))))
    return v[idx]


def markdown_table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "\n".join(
        "| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |"
        for r in rows
    )
    return head + body

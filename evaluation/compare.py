"""Collect results/*.json into the README tables (base vs SFT vs GRPO).

    python -m evaluation.compare --runs base,sft,grpo
"""

from __future__ import annotations

import argparse
import json

from .common import RESULTS


def load(name: str):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f(x) -> str:
    return "–" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="base,sft,grpo")
    runs = ap.parse_args().runs.split(",")

    print("### Tool calling (held-out templates and values)\n")
    print("| model | decision | tool | args | exact | json_ok | doc query R@3 |")
    print("|---|---|---|---|---|---|---|")
    for r in runs:
        t = load(f"toolcall_{r}.json")
        if t:
            o = t["overall"]
            print(f"| {r} | {f(o['decision'])} | {f(o['tool'])} | {f(o['args'])} | {f(o['exact'])} "
                  f"| {f(o['json_ok'])} | {f(t.get('doc_query_recall@3'))} |")

    print("\n### End-to-end answers\n")
    print("| model | fact recall | hallucinated numbers | citation rate (doc) | tool calls / turn | p50 s | p95 s |")
    print("|---|---|---|---|---|---|---|")
    for r in runs:
        e = load(f"e2e_{r}.json")
        if e:
            s = e["summary"]
            print(f"| {r} | {f(s['fact_recall'])} | {f(s['hallucinated_number_rate'])} | "
                  f"{f(s['citation_rate_doc'])} | {f(s['avg_tool_calls'])} | {f(s['latency_p50_s'])} | "
                  f"{f(s['latency_p95_s'])} |")

    print("\n### Serving (vLLM, fp16)\n")
    print("| model | concurrency | p50 s | p95 s | req/s | gen tok/s |")
    print("|---|---|---|---|---|---|")
    for r in runs:
        for row in load(f"latency_{r}.json") or []:
            print(f"| {r} | {row['concurrency']} | {f(row['p50_s'])} | {f(row['p95_s'])} | "
                  f"{f(row['req_per_s'])} | {f(row['gen_tokens_per_s'])} |")


if __name__ == "__main__":
    main()

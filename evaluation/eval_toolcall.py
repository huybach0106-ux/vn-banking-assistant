"""First-turn tool-calling evaluation on held-out phrasings and argument values.

Metrics (same scorer as the GRPO reward, see training/rewards.py):
  decision  – called a tool when it should / answered in text when it should not
  tool      – picked the right tool(s)
  args      – fraction of argument fields correct after normalisation
  exact     – everything correct (for clarify cases: actually asked a question)
  json_ok   – tool_call blocks parsed cleanly
  query_r@3 – for RAG questions: the model's rewritten query retrieves the gold section in top-3

    python -m evaluation.eval_toolcall --model bankbot-sft --name sft
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

from bankbot.parsing import parse_tool_calls
from training.rewards import registry, score

from .common import (
    GENERATED,
    RESULTS,
    add_llm_args,
    make_llm,
    markdown_table,
    read_jsonl,
    run_name,
    write_json,
)

METRICS = ["decision", "tool", "args", "exact", "json_ok"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(GENERATED / "eval_toolcall.jsonl"))
    add_llm_args(ap)
    a = ap.parse_args()

    rows = read_jsonl(a.data)[: a.limit]
    llm = make_llm(a, max_tokens=300)
    doc_tool = registry().get("tra_cuu_tai_lieu")
    per_intent: dict[str, list[dict]] = defaultdict(list)
    failures, latencies = [], []

    for i, r in enumerate(rows, 1):
        t0 = time.perf_counter()
        text = llm.chat(r["prompt"]).text
        latencies.append(time.perf_counter() - t0)
        s = score(text, r["gold"])
        parsed = parse_tool_calls(text)
        s["json_ok"] = 0.0 if parsed.errors else 1.0
        if r["intent"] == "doc":
            q = next((c.arguments.get("cau_hoi") for c in parsed.calls if c.name == "tra_cuu_tai_lieu"), None)
            ids = []
            if q:
                ids = [x["nguon"] for x in doc_tool.fn(doc_tool.args_model(cau_hoi=q))["ket_qua"]] if len(q) >= 3 else []
            s["query_r@3"] = float(r["gold"].get("gold_chunk") in ids)
        per_intent[r["intent"]].append(s)
        if s["exact"] < 1:
            failures.append({"intent": r["intent"], "user": r["prompt"][-1]["content"], "gold": r["gold"], "output": text})
        if i % 25 == 0:
            print(f"{i}/{len(rows)}")

    def mean(items, k):
        vals = [x[k] for x in items if k in x]
        return sum(vals) / len(vals) if vals else float("nan")

    table = [{"intent": k, "n": len(v), **{m: mean(v, m) for m in METRICS}} for k, v in sorted(per_intent.items())]
    everything = [x for v in per_intent.values() for x in v]
    overall = {"intent": "ALL", "n": len(everything), **{m: mean(everything, m) for m in METRICS}}
    table.append(overall)
    doc = per_intent.get("doc", [])
    summary = {
        "run": run_name(a),
        "overall": overall,
        "doc_query_recall@3": mean(doc, "query_r@3") if doc else None,
        "latency_s_mean": sum(latencies) / len(latencies),
        "per_intent": table,
    }
    print(markdown_table(table, ["intent", "n", *METRICS]))
    write_json(RESULTS / f"toolcall_{run_name(a)}.json", summary)
    write_json(RESULTS / f"toolcall_{run_name(a)}_failures.json", failures)


if __name__ == "__main__":
    main()

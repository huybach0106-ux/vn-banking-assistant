"""End-to-end evaluation of the full agent (model + tools + RAG + guardrails).

  fact_recall          – share of expected key numbers present in the final answer
  hallucinated_numbers – share of answers containing a number that appears in no tool output
                         and not in the user's message (the metric a bank cares most about)
  citation_rate        – RAG answers that cite a source
  steps / latency      – tool calls per question, p50/p95 latency

    python -m evaluation.eval_e2e --model bankbot-grpo --name grpo
"""

from __future__ import annotations

import argparse
import re

from bankbot.agent import BankingAgent
from bankbot.factory import build_tool_registry

from .common import (
    GENERATED,
    RESULTS,
    add_llm_args,
    make_llm,
    percentile,
    read_jsonl,
    run_name,
    write_json,
)

_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def norm_numbers(text: str) -> set[str]:
    """'9.333.333' -> '9333333'; '12,5' -> '12.5'; '12.0' -> '12'. Ignores 1-digit numbers."""
    out = set()
    for tok in _NUM.findall(text):
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", tok):  # Vietnamese thousands separator
            tok = tok.replace(".", "")
        tok = tok.replace(",", ".")
        try:
            val = float(tok)
        except ValueError:
            continue
        s = f"{val:.6f}".rstrip("0").rstrip(".")
        if len(s.replace(".", "")) >= 2:
            out.add(s)
    return out


def hallucinated(answer: str, evidence: str) -> set[str]:
    allowed = norm_numbers(evidence)
    # dates in tool outputs are ISO; also allow their parts
    for d in re.findall(r"\d{4}-\d{2}-\d{2}", evidence):
        allowed |= norm_numbers(d.replace("-", " "))
    return norm_numbers(answer) - allowed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(GENERATED / "eval_e2e.jsonl"))
    add_llm_args(ap)
    a = ap.parse_args()

    agent = BankingAgent(make_llm(a), build_tool_registry())
    rows = read_jsonl(a.data)[: a.limit]
    records, lat = [], []
    for r in rows:
        res = agent.run(r["question"])
        lat.append(res.latency_s)
        tool_text = "\n".join(m["content"] for m in res.messages if m["content"].startswith("<tool_response>"))
        bad = hallucinated(res.answer, tool_text + "\n" + r["question"])
        answer_nums = norm_numbers(res.answer)
        facts = [f for f in r["expected_facts"] if norm_numbers(f) and norm_numbers(f) <= answer_nums]
        records.append(
            {
                "intent": r["intent"],
                "question": r["question"],
                "answer": res.answer,
                "fact_recall": len(facts) / len(r["expected_facts"]) if r["expected_facts"] else 1.0,
                "hallucinated": sorted(bad),
                "cited": "[nguồn:" in res.answer,
                "steps": len(res.steps),
                "tools": [s.call.name for s in res.steps],
            }
        )

    n = len(records)
    doc = [x for x in records if x["intent"] == "doc"]
    summary = {
        "run": run_name(a),
        "n": n,
        "fact_recall": sum(x["fact_recall"] for x in records) / n,
        "hallucinated_number_rate": sum(bool(x["hallucinated"]) for x in records) / n,
        "citation_rate_doc": sum(x["cited"] for x in doc) / len(doc) if doc else None,
        "avg_tool_calls": sum(x["steps"] for x in records) / n,
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
    }
    for k, v in summary.items():
        print(f"{k:>26}: {v:.3f}" if isinstance(v, float) else f"{k:>26}: {v}")
    write_json(RESULTS / f"e2e_{run_name(a)}.json", {"summary": summary, "records": records})


if __name__ == "__main__":
    main()

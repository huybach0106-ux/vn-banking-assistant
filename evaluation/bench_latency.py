"""Throughput / latency benchmark against an OpenAI-compatible endpoint (e.g. fp16 vs 4-bit vLLM).

    python -m evaluation.bench_latency --model bankbot-grpo --concurrency 1,4,8 --requests 32
Record GPU memory separately with `nvidia-smi --query-gpu=memory.used --format=csv`.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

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


def main() -> None:
    ap = argparse.ArgumentParser()
    add_llm_args(ap)
    ap.add_argument("--concurrency", default="1,4,8")
    ap.add_argument("--requests", type=int, default=32)
    a = ap.parse_args()

    prompts = [r["prompt"] for r in read_jsonl(GENERATED / "eval_toolcall.jsonl")][: a.requests]
    llm = make_llm(a, max_tokens=256)

    def one(p):
        t0 = time.perf_counter()
        out = llm.chat(p)
        return time.perf_counter() - t0, out.completion_tokens

    results = []
    for c in (int(x) for x in a.concurrency.split(",")):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as ex:
            outs = list(ex.map(one, prompts))
        wall = time.perf_counter() - t0
        lats = [o[0] for o in outs]
        toks = sum(o[1] for o in outs)
        row = {
            "concurrency": c,
            "p50_s": percentile(lats, 50),
            "p95_s": percentile(lats, 95),
            "req_per_s": len(outs) / wall,
            "gen_tokens_per_s": toks / wall,
        }
        results.append(row)
        print(row)
    write_json(RESULTS / f"latency_{run_name(a)}.json", results)


if __name__ == "__main__":
    main()

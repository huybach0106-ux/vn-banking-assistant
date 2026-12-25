"""Retrieval evaluation: recall@k and MRR for BM25 / dense / hybrid, on seen vs held-out phrasings.

Runs offline (BM25 needs no download):  python -m evaluation.eval_rag --retrievers bm25
"""

from __future__ import annotations

import argparse
from collections import defaultdict

from bankbot.config import get_settings
from bankbot.rag import build_retriever, load_kb

from .common import GENERATED, RESULTS, markdown_table, read_jsonl, write_json


def evaluate(retriever, rows: list[dict], ks=(1, 3, 5)) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[r["phrasing"]].append(r)
        buckets["all"].append(r)
    out = {}
    for name, items in buckets.items():
        hits = {k: 0 for k in ks}
        rr = 0.0
        for r in items:
            ids = [h.chunk.chunk_id for h in retriever.search(r["question"], k=max(ks))]
            for k in ks:
                hits[k] += r["gold"] in ids[:k]
            rr += 1 / (ids.index(r["gold"]) + 1) if r["gold"] in ids else 0
        out[name] = {**{f"recall@{k}": hits[k] / len(items) for k in ks}, "mrr": rr / len(items), "n": len(items)}
    return out


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(GENERATED / "eval_rag.jsonl"))
    ap.add_argument("--retrievers", default="bm25", help="comma list: bm25,dense,hybrid")
    ap.add_argument("--dense_model", default=s.dense_model)
    a = ap.parse_args()

    rows = read_jsonl(a.data)
    chunks = load_kb(s.kb_dir)
    results, table = {}, []
    for kind in a.retrievers.split(","):
        res = evaluate(build_retriever(chunks, kind.strip(), a.dense_model), rows)
        results[kind] = res
        for split, m in res.items():
            table.append({"retriever": kind, "phrasing": split, **m})
    print(markdown_table(table, ["retriever", "phrasing", "n", "recall@1", "recall@3", "recall@5", "mrr"]))
    write_json(RESULTS / "rag_retrieval.json", results)


if __name__ == "__main__":
    main()

"""BM25, dense and hybrid (reciprocal-rank fusion) retrievers over KB chunks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .text import tokenize


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    def search(self, query: str, k: int = 3) -> list[Hit]: ...


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        # Index the section heading too: it is often the best keyword match.
        self._bm25 = BM25Okapi([tokenize(c.section + " " + c.text) for c in chunks])

    def search(self, query: str, k: int = 3) -> list[Hit]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


class DenseRetriever:
    """Sentence-embedding retriever (needs `pip install .[dense]`).

    Defaults to multilingual-e5, which expects "query: " / "passage: " prefixes.
    """

    def __init__(self, chunks: list[Chunk], model_name: str = "intfloat/multilingual-e5-small"):
        from sentence_transformers import SentenceTransformer  # lazy: optional dependency

        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self._e5 = "e5" in model_name.lower()
        passages = [("passage: " if self._e5 else "") + c.render() for c in chunks]
        self._emb = self.model.encode(passages, normalize_embeddings=True)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = self.model.encode([("query: " if self._e5 else "") + query], normalize_embeddings=True)
        scores = (self._emb @ q[0]).astype(float)
        order = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]


class HybridRetriever:
    """Reciprocal-rank fusion of several retrievers (robust to score scales)."""

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, depth: int = 20):
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.depth = depth

    def search(self, query: str, k: int = 3) -> list[Hit]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for r in self.retrievers:
            for rank, hit in enumerate(r.search(query, k=self.depth)):
                cid = hit.chunk.chunk_id
                by_id[cid] = hit.chunk
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        best = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [Hit(by_id[cid], score) for cid, score in best]


def build_retriever(chunks: list[Chunk], kind: str = "bm25", dense_model: str | None = None) -> Retriever:
    if kind == "bm25":
        return BM25Retriever(chunks)
    if kind == "dense":
        return DenseRetriever(chunks, dense_model or "intfloat/multilingual-e5-small")
    if kind == "hybrid":
        return HybridRetriever(
            [BM25Retriever(chunks), DenseRetriever(chunks, dense_model or "intfloat/multilingual-e5-small")]
        )
    raise ValueError(f"Unknown retriever kind: {kind!r} (use bm25 | dense | hybrid)")

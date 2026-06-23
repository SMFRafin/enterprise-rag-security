"""
cache.py — Semantic (meaning-aware) in-memory cache.

UPGRADE from original: No caching at all. Every identical or near-identical
question hit the LLM chain fresh, wasting latency and API credits.

This cache uses cosine similarity on embeddings to detect questions
that mean the same thing even if worded differently:
  "How many leave days do I get?" ≈ "What is my annual leave entitlement?"
"""
import numpy as np
from typing import Optional
from langchain_huggingface import HuggingFaceEmbeddings


class SemanticCache:
    def __init__(
        self,
        embedder: HuggingFaceEmbeddings,
        max_size: int = 100,
        threshold: float = 0.95,
    ):
        self.embedder = embedder
        self.max_size = max_size
        self.threshold = threshold
        # Each entry: (embedding_vector, answer, route, original_query)
        self._store: list[tuple[np.ndarray, str, str, str]] = []

    # ── Private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denom) if denom else 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    def get(self, query: str) -> Optional[dict]:
        """
        Returns cached result if a semantically similar query was seen before.
        Returns None on a cache miss.
        """
        if not self._store:
            return None

        query_emb = np.array(self.embedder.embed_query(query))
        best_sim, best_entry = 0.0, None

        for emb, answer, route, cached_query in self._store:
            sim = self._cosine_similarity(query_emb, emb)
            if sim > best_sim:
                best_sim, best_entry = sim, (answer, route, cached_query)

        if best_sim >= self.threshold and best_entry:
            answer, route, cached_query = best_entry
            return {
                "answer": answer,
                "route": route,
                "cached_query": cached_query,
                "similarity": best_sim,
            }
        return None

    def set(self, query: str, answer: str, route: str) -> None:
        """Store a query-answer pair. Evicts oldest entry when at capacity."""
        if len(self._store) >= self.max_size:
            self._store.pop(0)   # simple FIFO eviction
        emb = np.array(self.embedder.embed_query(query))
        self._store.append((emb, answer, route, query))

    def stats(self) -> dict:
        return {"size": len(self._store), "capacity": self.max_size}

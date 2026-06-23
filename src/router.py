"""
router.py — Async master router.

Flow per request:
  Cache check → Layer 1 (regex) → Layer 2 (embedding) → Layer 3 (LLM judge)
      → generate answer → cache result → write audit log → return

UPGRADES from original:
  - Semantic cache checked before any security layers (saves latency on repeats)
  - Fully async so FastAPI serves concurrent users without blocking
  - Audit log written on every path including cache hits
  - Result includes metadata (route, confidence, latency, layer_triggered)
"""
import time
from langchain_chroma import Chroma

from src.security import (
    layer1_regex_check,
    layer2_embedding_check,
    layer3_llm_gatekeeper,
)
from src.chains import generate_local_response, generate_cloud_response
from src.cache import SemanticCache
from src.audit import log_query


async def enterprise_router(
    user_query: str,
    secure_db: Chroma,
    public_db: Chroma,
    local_llm,
    cloud_llm,
    cache: SemanticCache,
) -> dict:
    print(f"\n[Query]: '{user_query}'")
    start = time.perf_counter()
    layer_triggered = "none"

    # ── 0. Semantic cache check ───────────────────────────────────────────────
    cached = cache.get(user_query)
    if cached:
        elapsed = (time.perf_counter() - start) * 1000
        print(f"  ✅ Cache HIT (similarity={cached['similarity']:.3f})")
        log_query(
            query=user_query,
            route=cached["route"],
            layer_triggered="cache",
            response_time_ms=elapsed,
            confidence=1.0,
            cache_hit=True,
            source_doc="cached",
        )
        return {
            "answer": cached["answer"],
            "route": cached["route"],
            "confidence": 1.0,
            "cache_hit": True,
            "response_time_ms": round(elapsed, 2),
            "layer_triggered": "cache",
            "source_doc": "cached",
        }

    # ── Security layers ───────────────────────────────────────────────────────
    print("  [Security Layers]")

    if layer1_regex_check(user_query):
        print("  ⚠  Layer 1: Regex keyword match — SECURE ROUTE 🚨")
        layer_triggered = "layer1_regex"
        result = await generate_local_response(user_query, secure_db, local_llm)

    elif layer2_embedding_check(user_query, secure_db):
        print("  ⚠  Layer 2: Embedding proximity — SECURE ROUTE 🚨")
        layer_triggered = "layer2_embedding"
        result = await generate_local_response(user_query, secure_db, local_llm)

    elif await layer3_llm_gatekeeper(user_query, local_llm):
        print("  ⚠  Layer 3: LLM gatekeeper flagged intent — SECURE ROUTE 🚨")
        layer_triggered = "layer3_gatekeeper"
        result = await generate_local_response(user_query, secure_db, local_llm)

    else:
        print("  ✅ All layers passed — CLOUD ROUTE")
        result = await generate_cloud_response(user_query, public_db, cloud_llm)

    # ── Cache + audit ─────────────────────────────────────────────────────────
    elapsed = (time.perf_counter() - start) * 1000
    cache.set(user_query, result["answer"], result["route"])
    log_query(
        query=user_query,
        route=result["route"],
        layer_triggered=layer_triggered,
        response_time_ms=elapsed,
        confidence=result["confidence"],
        cache_hit=False,
        source_doc=result.get("source_doc", "unknown"),
    )

    return {
        **result,
        "cache_hit": False,
        "response_time_ms": round(elapsed, 2),
        "layer_triggered": layer_triggered,
    }

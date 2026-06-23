"""
main.py — FastAPI application entry point.

Endpoints:
  GET  /health   — liveness check (are all components loaded?)
  GET  /stats    — aggregated query stats from the audit log
  POST /query    — main inference endpoint

Run with:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload

UPGRADE from original: bare script with no API, no concurrent users,
no structured responses. This wraps everything in a production-style
async HTTP API.
"""
import os
import yaml
from contextlib import asynccontextmanager
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq

from src.vector_store import get_embedder, get_vector_stores
from src.cache import SemanticCache
from src.router import enterprise_router
from src.audit import get_stats

# ── Bootstrap ─────────────────────────────────────────────────────────────────
load_dotenv()

with open("config.yaml") as f:
    _config = yaml.safe_load(f)

os.environ["HF_HOME"] = _config["paths"]["hf_home"]

# LangSmith traces every LangChain call automatically when these are set in .env:
#   LANGCHAIN_TRACING_V2=true
#   LANGCHAIN_API_KEY=...
#   LANGCHAIN_PROJECT=enterprise-rag-security

# ── Shared app state (initialised once at startup) ────────────────────────────
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all heavy resources once at startup; release at shutdown."""
    print("\n=== Initialising Enterprise RAG System ===")

    embedder = get_embedder()
    secure_db, public_db = get_vector_stores()

    _state["secure_db"] = secure_db
    _state["public_db"] = public_db
    _state["local_llm"] = ChatOllama(
        model=_config["models"]["local"], temperature=0
    )
    _state["cloud_llm"] = ChatGroq(
        model=_config["models"]["cloud"], temperature=0
    )
    _state["cache"] = SemanticCache(
        embedder=embedder,
        max_size=_config["cache"]["max_size"],
        threshold=_config["cache"]["similarity_threshold"],
    )

    print("=== System ready. ===\n")
    yield

    # Cleanup
    _state.clear()


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Enterprise RAG Security API",
    description="Multi-layer secure RAG with local/cloud hybrid routing",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, examples=["How many days of annual leave do I have?"])


class QueryResponse(BaseModel):
    answer: str
    route: str                  # "local_secure" | "cloud_public"
    confidence: float           # 0.0–1.0 self-rated by the LLM
    cache_hit: bool
    response_time_ms: float
    layer_triggered: str        # which security layer fired, or "none" / "cache"
    source_doc: str             # document ID that grounded the answer


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", summary="Liveness check")
async def health():
    """Returns 200 OK with component status. Useful for load balancer probes."""
    checks = {
        "secure_db":  "secure_db"  in _state,
        "public_db":  "public_db"  in _state,
        "local_llm":  "local_llm"  in _state,
        "cloud_llm":  "cloud_llm"  in _state,
        "cache":      "cache"      in _state,
    }
    overall = "healthy" if all(checks.values()) else "degraded"
    return {"status": overall, "components": checks}


@app.get("/stats", summary="Audit log statistics")
async def stats():
    """Aggregated query stats: cache hit rate, route distribution, avg latency."""
    return get_stats()


@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Submit a query",
    status_code=status.HTTP_200_OK,
)
async def query(request: QueryRequest):
    """
    Routes the query through 3 security layers, then generates an answer
    from either the local secure DB (Ollama phi4-mini) or public cloud DB (Groq).
    """
    if not _state:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="System is still initialising. Retry in a moment.",
        )
    try:
        result = await enterprise_router(
            user_query=request.query,
            secure_db=_state["secure_db"],
            public_db=_state["public_db"],
            local_llm=_state["local_llm"],
            cloud_llm=_state["cloud_llm"],
            cache=_state["cache"],
        )
        return QueryResponse(**result)
    except Exception as e:
        # Log and re-raise so the audit trail stays clean
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )

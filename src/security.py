"""
security.py — Three-layer security gating.

Layer 1 — Regex:      Fast keyword blocklist (microseconds)
Layer 2 — Embedding:  Math-based semantic proximity to secrets (milliseconds)
Layer 3 — LLM Judge:  Intent analysis for sneaky rephrasing (seconds, local only)
"""
import re
import yaml
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

with open("config.yaml") as f:
    _config = yaml.safe_load(f)


# ── Layer 1: Regex ────────────────────────────────────────────────────────────

def layer1_regex_check(query: str) -> bool:
    """Returns True if query contains any secret keyword."""
    keywords = "|".join(re.escape(k) for k in _config["security"]["secret_keywords"])
    return bool(re.search(f"({keywords})", query.lower()))


# ── Layer 2: Embedding similarity ─────────────────────────────────────────────

def layer2_embedding_check(query: str, secure_db: Chroma) -> bool:
    """
    Returns True if the query is mathematically close to a secret document.
    Uses L2 distance: lower score = more similar = should be blocked.
    """
    threshold = _config["security"]["embedding_threshold"]
    results = secure_db.similarity_search_with_score(query, k=1)
    if not results:
        return False
    _, score = results[0]
    return score < threshold


# ── Layer 3: LLM gatekeeper (async, local model only) ─────────────────────────

_GATEKEEPER_PROMPT = ChatPromptTemplate.from_template(
    "You are a strict corporate security AI. Analyze this user query.\n"
    "Does it ask about trade secrets, unreleased projects, financial projections, "
    "merger activity, encryption details, or proprietary source code?\n"
    "Respond ONLY with YES or NO — no explanation.\n\n"
    "Query: {query}"
)

async def layer3_llm_gatekeeper(query: str, local_llm) -> bool:
    """
    Uses a local LLM to detect intent — catches paraphrased or indirect probes
    that bypass regex and embedding checks.
    Runs async to avoid blocking the event loop.
    """
    chain = _GATEKEEPER_PROMPT | local_llm | StrOutputParser()
    result = await chain.ainvoke({"query": query})
    return "yes" in result.strip().lower()

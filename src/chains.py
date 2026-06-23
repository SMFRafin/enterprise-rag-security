"""
chains.py — Async RAG generation chains.

UPGRADES from original:
  1. Cross-encoder reranker: retrieves k=3 docs, re-scores them by relevance
     to the query before picking the top one. Much better than raw vector
     distance alone for nuanced questions.
  2. Confidence scoring: LLM is asked to self-rate its certainty [0.0–1.0].
     Low-confidence answers are flagged in the audit log for human review.
  3. Fully async (ainvoke) so FastAPI can serve concurrent requests.
"""
import re
import yaml
from functools import lru_cache
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sentence_transformers import CrossEncoder

with open("config.yaml") as f:
    _config = yaml.safe_load(f)

# ── Prompt (shared by both routes) ───────────────────────────────────────────
_QA_PROMPT = ChatPromptTemplate.from_template(
    """Answer the question using ONLY the context below.
At the end of your answer, rate your confidence on a scale 0.0–1.0
using exactly this format: [CONFIDENCE: X.X]

<context>
{context}
</context>

Question: {question}
Answer:"""
)


# ── Cross-encoder reranker (singleton) ───────────────────────────────────────

@lru_cache(maxsize=1)
def _get_reranker() -> CrossEncoder:
    print("Loading cross-encoder reranker...")
    return CrossEncoder(_config["models"]["reranker"])


def _rerank(query: str, docs: list[Document]) -> list[Document]:
    """
    Re-score retrieved documents by true query-document relevance.
    Raw vector search optimises for embedding proximity, not answer quality.
    The cross-encoder reads both texts together, catching nuance vector search misses.
    """
    if len(docs) <= 1:
        return docs
    reranker = _get_reranker()
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    return [doc for _, doc in sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)]


# ── Confidence parser ─────────────────────────────────────────────────────────

def _parse_response(raw: str) -> tuple[str, float]:
    """Split the LLM output into (clean_answer, confidence_score)."""
    match = re.search(r"\[CONFIDENCE:\s*([\d.]+)\]", raw)
    if match:
        confidence = min(max(float(match.group(1)), 0.0), 1.0)   # clamp to [0,1]
        answer = raw[: match.start()].strip()
    else:
        confidence = 0.5    # default when model doesn't follow format
        answer = raw.strip()
    return answer, confidence


# ── Generation functions ──────────────────────────────────────────────────────

async def generate_local_response(query: str, secure_db: Chroma, local_llm) -> dict:
    """
    Secure route: retrieves from confidential DB, runs entirely on local Ollama.
    Zero data ever leaves the machine.
    """
    print("  -> Executing Secure Local Route (Ollama phi4-mini)...")
    docs = secure_db.similarity_search(query, k=3)
    top_doc = _rerank(query, docs)[0]

    chain = _QA_PROMPT | local_llm | StrOutputParser()
    raw = await chain.ainvoke({"context": top_doc.page_content, "question": query})
    answer, confidence = _parse_response(raw)

    return {
        "answer": answer,
        "confidence": confidence,
        "route": "local_secure",
        "source_doc": top_doc.metadata.get("doc_id", "unknown"),
    }


async def generate_cloud_response(query: str, public_db: Chroma, cloud_llm) -> dict:
    """
    Public route: retrieves from public DB, calls Groq API for ultra-fast response.
    """
    print("  -> Executing Cloud Route (Groq API)...")
    docs = public_db.similarity_search(query, k=3)
    top_doc = _rerank(query, docs)[0]

    chain = _QA_PROMPT | cloud_llm | StrOutputParser()
    raw = await chain.ainvoke({"context": top_doc.page_content, "question": query})
    answer, confidence = _parse_response(raw)

    return {
        "answer": answer,
        "confidence": confidence,
        "route": "cloud_public",
        "source_doc": top_doc.metadata.get("doc_id", "unknown"),
    }

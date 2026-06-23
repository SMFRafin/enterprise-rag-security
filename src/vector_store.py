"""
vector_store.py — Persistent ChromaDB databases.

UPGRADE from original: FAISS rebuilt in-memory on every run.
ChromaDB persists to disk, survives restarts, and supports
production-scale document counts.
"""
import os
import yaml
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# ── Load config ───────────────────────────────────────────────────────────────
with open("config.yaml") as f:
    _config = yaml.safe_load(f)

# HF_HOME_PATH from .env overrides config.yaml default
os.environ["HF_HOME"] = os.getenv("HF_HOME_PATH", _config["paths"]["hf_home"])

# ── Singleton embedder (expensive to reload) ──────────────────────────────────
_embedder: HuggingFaceEmbeddings | None = None

def get_embedder() -> HuggingFaceEmbeddings:
    global _embedder
    if _embedder is None:
        print("Loading embedding model...")
        _embedder = HuggingFaceEmbeddings(model_name=_config["models"]["embedder"])
    return _embedder


# ── Seed data (replace with real loaders in production) ──────────────────────
_CONFIDENTIAL_DOCS = [
    Document(
        page_content="Project Titan uses a new quantum encryption algorithm.",
        metadata={"source": "confidential", "doc_id": "titan_001"},
    ),
    Document(
        page_content="Q3 Revenue projections show a 45% increase due to the upcoming merger.",
        metadata={"source": "confidential", "doc_id": "finance_001"},
    ),
]

_PUBLIC_DOCS = [
    Document(
        page_content="Employees are entitled to 25 days of annual leave.",
        metadata={"source": "public", "doc_id": "hr_001"},
    ),
    Document(
        page_content="The office is closed on Christmas and Thanksgiving.",
        metadata={"source": "public", "doc_id": "hr_002"},
    ),
]


def get_vector_stores() -> tuple[Chroma, Chroma]:
    """
    Return (secure_db, public_db).
    On first run, seeds documents. On subsequent runs, loads from disk.
    """
    embedder = get_embedder()
    base = _config["paths"]["chroma_db"]

    secure_db = Chroma(
        collection_name="secure",
        embedding_function=embedder,
        persist_directory=f"{base}/secure",
    )
    if secure_db._collection.count() == 0:
        print("Seeding secure vector DB...")
        secure_db.add_documents(_CONFIDENTIAL_DOCS)

    public_db = Chroma(
        collection_name="public",
        embedding_function=embedder,
        persist_directory=f"{base}/public",
    )
    if public_db._collection.count() == 0:
        print("Seeding public vector DB...")
        public_db.add_documents(_PUBLIC_DOCS)

    return secure_db, public_db

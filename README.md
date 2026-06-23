# Enterprise RAG Security System

A production-style Retrieval-Augmented Generation (RAG) system with a **three-layer security router** that keeps confidential data local while routing safe queries to fast cloud APIs.

---

## Architecture

```
User Query
    │
    ▼
[Semantic Cache] ──── HIT ────────────────────────────► Return cached answer
    │ MISS
    ▼
[Layer 1: Regex]  ── keyword match? ──► YES ──┐
    │ NO                                       │
    ▼                                          │
[Layer 2: Embedding]  ── close to secrets? ──► YES ──┤ Local Route
    │ NO                                       │  (Ollama phi4-mini)
    ▼                                          │  Zero data leaves machine
[Layer 3: LLM Judge]  ── bad intent? ──────► YES ──┘
    │ NO
    ▼
Cloud Route (Groq API) — fast, public queries only
```

---

## Features

- **3-layer security gating** — regex → embedding proximity → LLM intent judge
- **Hybrid LLM routing** — sensitive queries stay on local Ollama; safe queries use Groq API
- **Cross-encoder reranker** — retrieves k=3 docs then re-scores by true relevance before answering
- **Semantic cache** — cosine similarity cache catches rephrased duplicate questions
- **Confidence scoring** — LLM self-rates certainty; low-confidence answers are flagged
- **Persistent ChromaDB** — vector DB survives restarts, no rebuild on every run
- **CSV audit trail** — every query logged with route, latency, confidence, and which layer triggered
- **FastAPI** — async HTTP API with `/health`, `/stats`, and `/query` endpoints
- **LangSmith tracing** — full chain observability, latency, and token tracking
- **20 pytest tests** — unit + integration tests with mocks for all security layers

---

## Tech Stack

| Component | Technology |
|---|---|
| Framework | LangChain |
| Local LLM | Ollama (phi4-mini) |
| Cloud LLM | Groq API (llama3-8b-8192) |
| Embeddings | HuggingFace all-MiniLM-L6-v2 |
| Reranker | CrossEncoder ms-marco-MiniLM-L-6-v2 |
| Vector DB | ChromaDB (persistent) |
| API | FastAPI + Uvicorn |
| Tracing | LangSmith |
| Testing | Pytest + pytest-asyncio |

---

## Quickstart

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed and running with `phi4-mini` pulled
- Groq API key (free at [console.groq.com](https://console.groq.com))
- LangSmith API key (free at [smith.langchain.com](https://smith.langchain.com))

```bash
ollama pull phi4-mini
```

### Install

```bash
git clone https://github.com/YOUR_USERNAME/enterprise-rag-security
cd enterprise-rag-security

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY and LANGCHAIN_API_KEY
```

### Run

```bash
uvicorn main:app --reload
```

API is now live at `http://localhost:8000`

### Test

```bash
pytest tests/ -v
```

---

## API Endpoints

### `POST /query`
```json
// Request
{ "query": "How many days of annual leave do I have?" }

// Response
{
  "answer": "Employees are entitled to 25 days of annual leave.",
  "route": "cloud_public",
  "confidence": 0.95,
  "cache_hit": false,
  "response_time_ms": 312.4,
  "layer_triggered": "none",
  "source_doc": "hr_001"
}
```

### `GET /health`
```json
{
  "status": "healthy",
  "components": {
    "secure_db": true, "public_db": true,
    "local_llm": true, "cloud_llm": true, "cache": true
  }
}
```

### `GET /stats`
```json
{
  "total_queries": 42,
  "cache_hit_rate": 0.31,
  "secure_route_rate": 0.19,
  "flagged_low_confidence": 2,
  "avg_response_time_ms": 284.5
}
```

---

## Project Structure

```
├── main.py              # FastAPI app and lifespan startup
├── config.yaml          # All tuneable settings
├── .env.example         # Environment variable template
├── requirements.txt
├── src/
│   ├── vector_store.py  # ChromaDB persistent setup
│   ├── security.py      # 3-layer security checks
│   ├── chains.py        # Async RAG chains + reranker + confidence
│   ├── cache.py         # Semantic similarity cache
│   ├── audit.py         # CSV audit logger + stats aggregation
│   └── router.py        # Master async router
└── tests/
    └── test_security.py # 20 pytest tests
```

---

## Extending This Project

To use with real documents instead of mock data, replace the seed arrays in `src/vector_store.py` with LangChain document loaders:

```python
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
loader = DirectoryLoader("./docs/confidential", glob="**/*.pdf", loader_cls=PyPDFLoader)
confidential_docs = loader.load()
```

---

## License

MIT

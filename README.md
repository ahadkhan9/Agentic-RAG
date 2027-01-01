# Agentic-RAG

Document Q&A service for manufacturing manuals, SOPs, and spreadsheets using a `Router -> Retriever -> Generator` pipeline built with FastAPI (native SSE), Streamlit, Milvus Lite, and Gemini.

[![CI](https://github.com/ahadkhan9/Agentic-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/ahadkhan9/Agentic-RAG/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10--3.13-blue.svg)](pyproject.toml)

## Quickstart

Requires Python 3.10–3.13, [`uv`](https://docs.astral.sh/uv/), and a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/ahadkhan9/Agentic-RAG.git && cd Agentic-RAG
uv sync --group dev --no-install-project && cp .env.example .env
uv run --no-sync uvicorn api:app --reload
```

To run the Streamlit UI in a second terminal:

```bash
uv run --no-sync streamlit run app.py
```

Or run both together in Docker (`docker build -t agentic-rag . && docker run -p 8000:8000 -p 8501:8501 agentic-rag`).

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI (app.py)"] --> Orch["Orchestrator (agents/orchestrator.py)"]
    API["FastAPI + SSE (api.py)"] --> Orch
    Orch --> Router["Router (agents/router.py)"]
    Router -->|intent + sub-queries| Ret["Retriever (agents/retriever.py)"]
    Ret --> Milvus[("Milvus Lite (milvus_data.db)")]
    Ret --> Gen["Generator (agents/generator.py)"]
    Gen --> Gemini["Gemini API (LLM + Embeddings)"]
    Ingest["Loader & Chunker (ingestion/)"] --> Reg[("JSON Registry (data/doc_registry.json)")]
    Ingest --> Milvus
```

Query flow (`agents/orchestrator.py`):
1. **Router** (`agents/router.py`) calls Gemini to classify each query into one of six intents: `retrieval`, `summary`, `comparison`, `synthesis`, `direct`, or `clarify` (falling back to `retrieval` on invalid JSON).
2. **Retriever** (`agents/retriever.py`) runs a single intent-matched Milvus Lite dense cosine search (`gemini-embedding-001`, 3072 dims by default) with neighbor expansion, optional `file_type` filtering, or full-document fetch for summaries.
3. **Generator** (`agents/generator.py`) wraps escaped `<user_query>` input and generates blocking or streamed answers (`gemini-3.1-flash-lite-preview` by default). Summaries over 30 chunks use map-reduce batching.

## API Endpoints

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/` | Public | Health check (`status`, `service`, `version`) |
| `POST` | `/ingest` | Gemini key (+ `RAG_API_KEY` if set) | Upload & index PDF, DOCX, XLSX, PPTX, or TXT |
| `POST` | `/query` | Gemini key (+ `RAG_API_KEY` if set) | Blocking Q&A returning `intent`, `response`, `citations`, `sub_queries` |
| `POST` | `/query/stream` | Gemini key (+ `RAG_API_KEY` if set) | Native FastAPI SSE stream emitting `meta`, `token`, `done`, and `error` events |
| `GET` | `/documents` | `RAG_API_KEY` if set | List registered documents from `data/doc_registry.json` |
| `GET` | `/stats` | `RAG_API_KEY` if set | Milvus collection existence and entity count |
| `DELETE` | `/reset` | `RAG_API_KEY` if set | Drop collection, clear document registry, and delete uploaded files |

Auth headers:
- **`X-RAG-API-Key: <key>`** or **`Authorization: Bearer <key>`** — optional server access key controlled by `RAG_API_KEY`. Leave unset for local dev; **set it before exposing the API beyond localhost**.
- **`X-API-Key: <gemini-key>`** — per-request Gemini API key (falls back to `GOOGLE_API_KEY` env var if omitted).

Example query:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $GOOGLE_API_KEY" \
  -d '{"query": "What is the LOTO procedure for maintenance?", "top_k": 5}'
```

## Module Overview

- `api.py` — FastAPI app, CORS, optional `RAG_API_KEY` middleware, bounded upload validation, native SSE streaming
- `app.py` — Streamlit chat UI (`@st.fragment` streaming, HTML-escaped cards, deduplicated uploads per session)
- `config.py` — Env-backed dataclass configuration
- `utils.py` — Per-request `google-genai` client factory, API key format check, exponential backoff retry
- `agents/` — `router.py`, `retriever.py`, `generator.py`, `orchestrator.py`
- `ingestion/` — `loader.py` (PDF, DOCX, XLSX, PPTX, TXT) and `chunker.py` (sentence-aware + table chunking)
- `vectordb/` — `milvus_client.py` (Milvus Lite dense cosine search + sanitized filter helpers) and `doc_registry.py` (JSON metadata store)
- `data/samples/` — 10 sample manufacturing documents (PDF, DOCX, XLSX, PPTX, TXT)
- `docs/system-design.pdf` — Earlier design snapshot (predates the Gemini-only v3 implementation; kept for reference)
- `tests/` — Key-free `pytest` unit and FastAPI `TestClient` suite

## Scope & Limits

- **Cloud LLM only:** This codebase uses the Gemini API (`google-genai`) for both generation and embeddings. There is no Ollama, local LLM, or `sentence-transformers` integration in the code today.
- **Dense search only:** Retrieval uses Milvus Lite dense cosine similarity (`IVF_FLAT`). BM25, hybrid search, and reranking are not implemented.
- **Sequential routing, not an autonomous agent loop:** The router runs one LLM classification call and dispatches to Python functions. There is no tool-calling loop, reflection, or retry-with-critique.
- **Unverified citations:** Returned citations list the retrieved chunks sent to the model (and SSE emits them in `meta` before tokens stream). The code does not verify whether each sentence in the generated answer is entailed by its cited chunk.
- **Single-process local storage:** Milvus Lite (`milvus_data.db`) and `data/doc_registry.json` are file-backed and suited for single-worker local or small-container deployments, not horizontally scaled production clusters.
- **Auth defaults:** When `RAG_API_KEY` is unset, `/documents`, `/stats`, and `/reset` are open for local development. Always set `RAG_API_KEY` and explicit `ALLOWED_ORIGINS` before deploying remotely.
- **API key check is format-only:** `validate_api_key()` checks Gemini key shape (`AIza` + 35 chars); actual validity is checked by the Gemini API on call.
- **No eval benchmarks:** No accuracy or latency benchmark suite is shipped in this repository.

## Development

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for PR guidelines and good first issues. Licensed under the [MIT License](LICENSE).

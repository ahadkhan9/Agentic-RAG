# AGENTS.md — Agentic-RAG

Guide for coding agents working in this repository.

## Architecture Map

Pipeline flow: `api.py` / `app.py` -> `agents/orchestrator.py` -> `agents/router.py` -> `agents/retriever.py` -> `agents/generator.py`

| Path | Responsibility |
| --- | --- |
| `api.py` | FastAPI backend: optional `RAG_API_KEY` middleware, CORS, upload sanitization, native SSE (`/query/stream`) |
| `app.py` | Streamlit UI reusing `process_query_stream` and upload helpers from `api.py` |
| `config.py` | Env-backed dataclass config (`parse_allowed_origins`, storage paths, limits, keys) |
| `utils.py` | Per-call `genai.Client` creation, API key format check, retry helper, blocking/streaming Gemini calls |
| `metrics.py` | Session-scoped token/cost tracker (used by Streamlit UI) |
| `logger.py` | Console + daily rotating-by-date file logger (`logs/`) |
| `agents/router.py` | LLM intent classifier (`retrieval`, `summary`, `comparison`, `synthesis`, `direct`, `clarify`) |
| `agents/retriever.py` | Milvus dense cosine search, neighbor expansion, multi-query dedup, context/citation formatting |
| `agents/generator.py` | Escaped `<user_query>` prompts, RAG/summary (map-reduce >30 chunks)/comparison/synthesis generation |
| `agents/orchestrator.py` | Single-pass dispatch (`_resolve` runs only the retrieval strategy needed by the chosen intent) |
| `ingestion/loader.py` | PDF (`max_doc_pages` enforced), DOCX (safe heading regex), XLSX/XLS, PPTX, TXT extraction |
| `ingestion/chunker.py` | Bounded sentence-aware text chunker (`0 <= overlap < chunk_size`) + header-preserving table chunker |
| `vectordb/milvus_client.py` | Thread-safe Milvus Lite handle (no stored API keys), sanitized scalar filter helpers |
| `vectordb/doc_registry.py` | Lock-guarded, atomically persisted JSON document registry cleared on reset |
| `data/samples/` | Sample manufacturing SOPs/manuals/spreadsheets |
| `docs/system-design.pdf` | Earlier design snapshot (predates the Gemini-only v3 code) |
| `tests/` | Key-free `pytest` suite mocking Gemini and Milvus |

## Invariants

- Never store per-request Gemini API keys on global singletons (`MilvusClient` takes `api_key` per method call).
- Never pass unsanitized strings into Milvus `filter` expressions — always use `build_eq_filter()` / `validate_filter_expr()`.
- Always escape untrusted user/document text with `html.escape(..., quote=False)` inside XML prompt tags and `html.escape(...)` before Streamlit `unsafe_allow_html=True`.
- Never enable `allow_credentials=True` when `allowed_origins` contains `"*"`.
- Keep `pyproject.toml` and `requirements.txt` aligned.
- Never commit secrets, `.env`, `milvus_data.db`, `data/doc_registry.json`, or uploaded documents.

## Commands

```bash
uv sync --group dev --no-install-project
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync python -m compileall -q .
uv run --no-sync pytest
```

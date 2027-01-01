# Contributing to Agentic-RAG

Thanks for contributing. This repo is intentionally small so you can trace the full `Router -> Retriever -> Generator` flow in one sitting.

## Local Setup

Requires Python 3.10–3.13 and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ahadkhan9/Agentic-RAG.git
cd Agentic-RAG
uv sync --group dev --no-install-project
cp .env.example .env
```

No API keys are required to run the test suite or linter.

## Checks Before Opening a PR

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync python -m compileall -q .
uv run --no-sync pytest
```

## Pull Request Guidelines

- Keep changes focused on one fix or feature.
- Add or update `pytest` coverage under `tests/` for any behavior change. Mock Gemini and Milvus so CI stays fast and key-free.
- Keep `pyproject.toml` and `requirements.txt` in sync when changing dependencies.
- Never commit `.env` files, API keys, uploaded files, or local database files.
- Tip: use GitHub's noreply email address for commits (`<id>+<username>@users.noreply.github.com`).

## Good First Issues

- Add a Markdown / CSV document loader in `ingestion/loader.py` with tests.
- Add a pluggable local LLM / embedding provider (e.g., Ollama or SentenceTransformers) behind a clean interface.
- Add optional BM25 + RRF hybrid ranking in `agents/retriever.py` (Milvus Lite currently runs dense cosine search only).
- Add post-generation citation verification checking that cited `[Source N]` indices exist and appear grounded in retrieved chunks.
- Add pagination or delete-single-document endpoint (`DELETE /documents/{doc_id}`).

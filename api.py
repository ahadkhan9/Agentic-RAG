"""
FastAPI Backend

REST API for document ingestion, querying, and SSE streaming.
Uses native FastAPI SSE (0.135+) with EventSourceResponse and ServerSentEvent.

Authentication:
- Optional server access key: when ``RAG_API_KEY`` is set, non-health endpoints
  require ``X-RAG-API-Key: <key>`` or ``Authorization: Bearer <key>``.
  When unset, endpoints stay open for local development.
- Gemini API key: endpoints that call Gemini accept ``X-API-Key`` per request,
  falling back to ``GOOGLE_API_KEY`` from the environment.
"""

import hmac
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Optional

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from agents.orchestrator import ingest_document, process_query, process_query_stream
from config import config
from logger import get_logger
from utils import validate_api_key
from vectordb.doc_registry import clear_registry
from vectordb.doc_registry import list_documents as list_registered_docs
from vectordb.milvus_client import get_milvus_client

logger = get_logger("API")

ALLOWED_EXTENSIONS = frozenset({".pdf", ".docx", ".xlsx", ".pptx", ".txt"})
_UPLOAD_CHUNK_BYTES = 1024 * 1024
UPLOAD_DIR = Path(config.upload_dir)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = config.max_upload_size_mb * 1024 * 1024


def sanitize_upload_filename(
    filename: Optional[str],
    allowed_extensions: frozenset[str] = ALLOWED_EXTENSIONS,
) -> str:
    """Validate and return a safe basename for an uploaded file."""
    if not filename or not filename.strip():
        raise ValueError("Missing filename.")
    if "\x00" in filename or "\n" in filename or "\r" in filename:
        raise ValueError("Invalid characters in filename.")

    # Normalize Windows separators before stripping directories so ../ and ..\ both strip
    normalized = filename.replace("\\", "/")
    safe_name = PurePosixPath(normalized).name.strip()
    if not safe_name or safe_name in {".", ".."} or safe_name.startswith("."):
        raise ValueError("Invalid filename.")

    file_ext = Path(safe_name).suffix.lower()
    if file_ext not in allowed_extensions:
        if file_ext == ".xls":
            raise ValueError("Unsupported file type: .xls (please convert to .xlsx).")
        raise ValueError(f"Unsupported file type: {file_ext or '(none)'}")

    return safe_name


def resolve_safe_upload_path(upload_dir: Path, safe_filename: str) -> Path:
    """Resolve an upload path and verify it stays strictly inside ``upload_dir``."""
    base = upload_dir.resolve()
    target = (base / safe_filename).resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError("Invalid upload path.")
    return target


async def _read_upload_bounded(file: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file in chunks and abort as soon as it exceeds ``max_bytes``."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds max upload size of {config.max_upload_size_mb} MB.",
            )
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return b"".join(chunks)


def _extract_server_api_key(request: Request) -> str:
    header_key = request.headers.get("X-RAG-API-Key", "").strip()
    if header_key:
        return header_key
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return ""


def _public_paths() -> set[str]:
    paths = {"/"}
    if config.enable_docs:
        paths.update({"/docs", "/openapi.json", "/docs/oauth2-redirect"})
    return paths


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    application = FastAPI(
        title="Agentic RAG API",
        description="Document Q&A API with Gemini, Milvus Lite, and native SSE streaming",
        version="3.0.0",
        docs_url="/docs" if config.enable_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if config.enable_docs else None,
    )

    allow_credentials = "*" not in config.allowed_origins
    application.add_middleware(
        CORSMiddleware,
        allow_origins=config.allowed_origins,
        allow_credentials=allow_credentials,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "X-RAG-API-Key", "Authorization"],
    )

    @application.middleware("http")
    async def optional_api_key_auth(request: Request, call_next):
        """Enforce RAG_API_KEY when configured; stay open for local dev when unset."""
        expected_key = config.rag_api_key
        if expected_key and request.method != "OPTIONS" and request.url.path not in _public_paths():
            provided = _extract_server_api_key(request)
            if not provided or not hmac.compare_digest(provided, expected_key):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Invalid or missing RAG API key."},
                )
        return await call_next(request)

    return application


app = create_app()


# --------------------------------------------------------------------------
# Dependencies
# --------------------------------------------------------------------------


def get_api_key(request: Request) -> str:
    """Resolve the Gemini API key from X-API-Key header or GOOGLE_API_KEY env var."""
    api_key = request.headers.get("X-API-Key", "").strip() or config.google_api_key
    if not api_key:
        raise HTTPException(status_code=401, detail="Missing Gemini API key.")
    if not validate_api_key(api_key):
        raise HTTPException(status_code=401, detail="Invalid Gemini API key format.")
    return api_key


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=20)


class QueryResponse(BaseModel):
    query: str
    intent: str
    response: str
    citations: list[dict]
    sub_queries: Optional[list[str]] = None


class IngestResponse(BaseModel):
    filename: str
    chunks_created: int
    summary: str
    topics: str
    message: str


class StatsResponse(BaseModel):
    collection_exists: bool
    collection_name: str
    num_documents: int


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------


@app.get("/")
def root() -> dict:
    return {"status": "healthy", "service": "Agentic RAG API", "version": "3.0.0"}


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest, api_key: str = Depends(get_api_key)) -> QueryResponse:
    try:
        result = process_query(request.query, top_k=request.top_k, api_key=api_key)
        return QueryResponse(
            query=result.query,
            intent=result.intent.value,
            response=result.response,
            citations=[
                {
                    "source_file": c.source_file,
                    "page_number": c.page_number,
                    "section": c.section,
                    "excerpt": c.excerpt,
                }
                for c in result.citations
            ],
            sub_queries=result.sub_queries,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Query processing failed: %s", exc)
        raise HTTPException(status_code=500, detail="Internal processing error.") from exc


@app.post("/query/stream", response_class=EventSourceResponse)
def query_stream(
    request: QueryRequest, api_key: str = Depends(get_api_key)
) -> Iterable[ServerSentEvent]:
    """Stream query response via native FastAPI SSE.

    Events:
    - event: meta   — JSON with intent, citations (retrieved chunks), sub_queries
    - event: token  — streamed text chunk (raw_data, no JSON encoding)
    - event: error  — JSON with detail when routing, retrieval, or streaming fails
    - event: done   — signals completion
    """
    try:
        stream_ctx, text_stream = process_query_stream(
            request.query, top_k=request.top_k, api_key=api_key
        )
        meta = {
            "intent": stream_ctx.intent.value,
            "sub_queries": stream_ctx.sub_queries or [],
            "citations": [
                {
                    "source_file": c.source_file,
                    "page_number": c.page_number,
                    "section": c.section,
                    "excerpt": c.excerpt,
                }
                for c in stream_ctx.citations
            ],
        }
        yield ServerSentEvent(data=meta, event="meta")

        for chunk in text_stream:
            yield ServerSentEvent(raw_data=chunk, event="token")

        yield ServerSentEvent(raw_data="[DONE]", event="done")
    except ValueError as exc:
        yield ServerSentEvent(data={"detail": str(exc)}, event="error")
    except Exception as exc:
        logger.exception("Streaming query failed: %s", exc)
        yield ServerSentEvent(data={"detail": "Internal streaming error."}, event="error")


@app.post("/ingest", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...), api_key: str = Depends(get_api_key)
) -> IngestResponse:
    try:
        safe_filename = sanitize_upload_filename(file.filename)
        file_path = resolve_safe_upload_path(UPLOAD_DIR, safe_filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    content = await _read_upload_bounded(file, MAX_UPLOAD_BYTES)

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    try:
        file_path.write_bytes(content)
    except OSError as exc:
        logger.exception("Failed to write upload %s: %s", safe_filename, exc)
        raise HTTPException(status_code=500, detail="Failed to save file.") from exc

    try:
        stats = await run_in_threadpool(ingest_document, str(file_path), api_key=api_key)
        return IngestResponse(
            filename=safe_filename,
            chunks_created=stats["chunks_inserted"],
            summary=stats.get("summary", ""),
            topics=stats.get("topics", ""),
            message=f"Ingested {safe_filename}",
        )
    except ValueError as exc:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        file_path.unlink(missing_ok=True)
        logger.exception("Failed to ingest %s: %s", safe_filename, exc)
        raise HTTPException(status_code=500, detail="Failed to ingest.") from exc


@app.get("/documents")
def list_documents() -> dict:
    docs = list_registered_docs()
    return {
        "documents": [
            {
                "doc_id": d.doc_id,
                "filename": d.filename,
                "summary": d.summary,
                "topics": d.topics,
                "chunk_count": d.chunk_count,
                "total_chars": d.total_chars,
            }
            for d in docs
        ]
    }


@app.get("/stats", response_model=StatsResponse)
def get_stats() -> StatsResponse:
    try:
        client = get_milvus_client()
        stats = client.get_collection_stats()
        return StatsResponse(
            collection_exists=stats.get("exists", False),
            collection_name=stats.get("name", ""),
            num_documents=stats.get("num_entities", 0),
        )
    except Exception as exc:
        logger.warning("Failed to fetch stats: %s", exc)
        return StatsResponse(collection_exists=False, collection_name="", num_documents=0)


@app.delete("/reset")
def reset_collection() -> dict:
    try:
        client = get_milvus_client()
        client.delete_collection()
        clear_registry()
        if UPLOAD_DIR.exists():
            base = UPLOAD_DIR.resolve()
            for entry in base.iterdir():
                if (
                    entry.is_file()
                    and entry.name != ".gitkeep"
                    and entry.resolve().is_relative_to(base)
                ):
                    entry.unlink()
        return {"message": "Reset successfully"}
    except Exception as exc:
        logger.exception("Failed to reset: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to reset.") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

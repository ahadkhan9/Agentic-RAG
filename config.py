"""
Agentic RAG System Configuration

Gemini-only configuration with embedded Milvus Lite storage.
API key can come from .env (server default) or per-request (X-API-Key header).
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:8501",
    "http://127.0.0.1:8501",
]


def parse_allowed_origins(raw: str | None) -> list[str]:
    """Parse comma-separated CORS origins, falling back to local Streamlit dev."""
    if not raw or not raw.strip():
        return list(DEFAULT_ALLOWED_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or list(DEFAULT_ALLOWED_ORIGINS)


@dataclass
class Config:
    """Application configuration — Gemini + Milvus Lite deployment."""

    # Storage paths
    milvus_db_path: str = field(
        default_factory=lambda: os.getenv("MILVUS_DB_PATH", "./milvus_data.db")
    )
    doc_registry_path: str = field(
        default_factory=lambda: os.getenv("DOC_REGISTRY_PATH", "data/doc_registry.json")
    )
    upload_dir: str = field(default_factory=lambda: os.getenv("UPLOAD_DIR", "data/uploads"))

    # Milvus collection
    collection_name: str = field(default_factory=lambda: os.getenv("COLLECTION_NAME", "documents"))

    # Gemini LLM
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
    )

    # Gemini Embeddings
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    )
    embedding_dim: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "3072")))

    # Chunking
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "512")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "50")))

    # Retrieval
    max_context_chars: int = field(
        default_factory=lambda: int(os.getenv("MAX_CONTEXT_CHARS", "30000"))
    )
    default_top_k: int = field(default_factory=lambda: int(os.getenv("DEFAULT_TOP_K", "10")))
    broad_top_k: int = field(default_factory=lambda: int(os.getenv("BROAD_TOP_K", "20")))
    max_summary_chunks: int = field(
        default_factory=lambda: int(os.getenv("MAX_SUMMARY_CHUNKS", "100"))
    )

    # Session
    session_timeout_minutes: int = field(
        default_factory=lambda: int(os.getenv("SESSION_TIMEOUT_MINUTES", "60"))
    )

    # Server-level Gemini API key (optional — callers can pass X-API-Key per request)
    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", "").strip())

    # Optional server access key for FastAPI routes (open for local dev when unset)
    rag_api_key: str = field(default_factory=lambda: os.getenv("RAG_API_KEY", "").strip())

    # Security & limits
    max_upload_size_mb: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))
    )
    max_doc_pages: int = field(default_factory=lambda: int(os.getenv("MAX_DOC_PAGES", "500")))
    enable_docs: bool = field(
        default_factory=lambda: os.getenv("ENABLE_DOCS", "false").lower() == "true"
    )
    allowed_origins: list[str] = field(
        default_factory=lambda: parse_allowed_origins(os.getenv("ALLOWED_ORIGINS"))
    )


config = Config()

"""
Milvus Vector Database Client

Handles connection, collection management, and dense cosine vector search.
Uses Milvus Lite for local deployment (no Docker required).
Embeddings are generated per request via the Gemini API (gemini-embedding-001).

Supports:
- doc_id field for document-level queries
- position field (0.0-1.0) for neighbor expansion
- chunk_total for coverage tracking
- sanitized scalar filter expressions passed safely to Milvus search/query
"""

import threading
from typing import Optional

from config import config
from ingestion.chunker import TextChunk
from logger import get_logger
from utils import call_with_retry, get_gemini_client

logger = get_logger("MilvusClient")

ALLOWED_FILTER_FIELDS = frozenset({"doc_id", "file_type", "source_file"})
_UNSAFE_FILTER_TOKENS = ("\x00", "\n", "\r", ";", "--")


def escape_milvus_string(value: str) -> str:
    """Escape a string literal for double-quoted Milvus filter expressions."""
    if any(ch in value for ch in ("\x00", "\n", "\r")):
        raise ValueError("Filter value must not contain control characters.")
    return value.replace("\\", "\\\\").replace('"', '\\"')


def build_eq_filter(field: str, value: str) -> str:
    """Build a safe equality filter expression for an allowlisted scalar field."""
    if field not in ALLOWED_FILTER_FIELDS:
        raise ValueError(f"Unsupported filter field: {field}")
    return f'{field} == "{escape_milvus_string(value)}"'


def validate_filter_expr(filter_expr: Optional[str]) -> str:
    """Validate an optional Milvus filter expression before forwarding it."""
    if not filter_expr or not filter_expr.strip():
        return ""
    cleaned = filter_expr.strip()
    if any(token in cleaned for token in _UNSAFE_FILTER_TOKENS):
        raise ValueError("Filter expression contains disallowed characters.")
    return cleaned


class MilvusClient:
    """Client for Milvus Lite dense vector operations with per-call Gemini API keys."""

    def __init__(self, db_path: Optional[str] = None):
        self.collection_name = config.collection_name
        self.db_path = db_path or config.milvus_db_path

        from pymilvus import MilvusClient as PyMilvusClient

        logger.info(f"Connecting to Milvus Lite ({self.db_path})")
        self._client = PyMilvusClient(self.db_path)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create collection with doc_id and position fields if missing."""
        from pymilvus import DataType

        if self._client.has_collection(self.collection_name):
            logger.debug(f"Collection '{self.collection_name}' exists")
            return

        logger.info(f"Creating collection '{self.collection_name}'")

        schema = self._client.create_schema(auto_id=True, enable_dynamic_field=True)

        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(
            field_name="vector",
            datatype=DataType.FLOAT_VECTOR,
            dim=config.embedding_dim,
        )
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="source_file", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="file_type", datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name="page_number", datatype=DataType.INT32)
        schema.add_field(field_name="section", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="chunk_index", datatype=DataType.INT32)
        schema.add_field(field_name="doc_id", datatype=DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="position", datatype=DataType.FLOAT)  # 0.0 to 1.0
        schema.add_field(field_name="chunk_total", datatype=DataType.INT32)

        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type="IVF_FLAT",
            metric_type="COSINE",
            params={"nlist": 128},
        )

        self._client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        logger.info(f"Collection '{self.collection_name}' created")

    # ------------------------------------------------------------------
    # Embeddings via Gemini API (per-call client, no shared key state)
    # ------------------------------------------------------------------

    def embed_text(self, text: str, api_key: Optional[str] = None, metrics=None) -> list[float]:
        """Generate an embedding for a single text using a per-request Gemini client."""
        client = get_gemini_client(api_key)

        def _call():
            return client.models.embed_content(
                model=config.embedding_model,
                contents=text,
            )

        result = call_with_retry(_call)
        if metrics is not None:
            metrics.record_embedding_call(1, len(text))
        return result.embeddings[0].values

    def embed_texts(
        self, texts: list[str], api_key: Optional[str] = None, metrics=None
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts in batches of 100."""
        all_embeddings: list[list[float]] = []
        batch_size = 100
        client = get_gemini_client(api_key)

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            def _call(b=batch):
                return client.models.embed_content(
                    model=config.embedding_model,
                    contents=b,
                )

            result = call_with_retry(_call)
            all_embeddings.extend([e.values for e in result.embeddings])
            if metrics is not None:
                metrics.record_embedding_call(len(batch), sum(len(t) for t in batch))

        return all_embeddings

    # ------------------------------------------------------------------
    # CRUD & Vector Search
    # ------------------------------------------------------------------

    def insert_chunks(
        self,
        chunks: list[TextChunk],
        doc_id: str = "",
        api_key: Optional[str] = None,
        metrics=None,
    ) -> int:
        """Insert text chunks with doc_id and position metadata."""
        if not chunks:
            return 0

        logger.debug(f"Embedding {len(chunks)} chunks via Gemini API...")
        total = len(chunks)
        contents = [c.content for c in chunks]
        embeddings = self.embed_texts(contents, api_key=api_key, metrics=metrics)

        data = []
        for i, chunk in enumerate(chunks):
            data.append(
                {
                    "vector": embeddings[i],
                    "content": chunk.content,
                    "source_file": chunk.source_file,
                    "file_type": chunk.file_type,
                    "page_number": chunk.page_number or 0,
                    "section": chunk.section or "",
                    "chunk_index": chunk.chunk_index,
                    "doc_id": doc_id,
                    "position": round(i / max(total - 1, 1), 4),
                    "chunk_total": total,
                }
            )

        logger.debug("Inserting chunks into Milvus...")
        self._client.insert(collection_name=self.collection_name, data=data)
        logger.info(f"Inserted {len(chunks)} chunks (doc_id={doc_id})")
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_expr: Optional[str] = None,
        api_key: Optional[str] = None,
        metrics=None,
    ) -> list[dict]:
        """Perform dense cosine vector search with optional scalar filtering."""
        validated_filter = validate_filter_expr(filter_expr)
        query_embedding = self.embed_text(query, api_key=api_key, metrics=metrics)

        search_kwargs = {
            "collection_name": self.collection_name,
            "data": [query_embedding],
            "limit": top_k,
            "search_params": {"metric_type": "COSINE", "params": {"nprobe": 10}},
            "output_fields": [
                "content",
                "source_file",
                "file_type",
                "page_number",
                "section",
                "doc_id",
                "position",
                "chunk_total",
            ],
        }
        if validated_filter:
            search_kwargs["filter"] = validated_filter

        results = self._client.search(**search_kwargs)

        documents = []
        for hits in results:
            for hit in hits:
                entity = hit["entity"]
                documents.append(
                    {
                        "id": hit["id"],
                        "score": hit["distance"],
                        "content": entity.get("content"),
                        "source_file": entity.get("source_file"),
                        "file_type": entity.get("file_type"),
                        "page_number": entity.get("page_number"),
                        "section": entity.get("section"),
                        "doc_id": entity.get("doc_id", ""),
                        "position": entity.get("position", 0.0),
                        "chunk_total": entity.get("chunk_total", 0),
                    }
                )

        return documents

    def get_chunks_by_doc_id(self, doc_id: str) -> list[dict]:
        """Fetch chunks for a given document, ordered by position."""
        filter_expr = build_eq_filter("doc_id", doc_id)
        results = self._client.query(
            collection_name=self.collection_name,
            filter=filter_expr,
            output_fields=[
                "content",
                "source_file",
                "file_type",
                "page_number",
                "section",
                "doc_id",
                "position",
                "chunk_total",
                "chunk_index",
            ],
            limit=config.max_summary_chunks,
        )
        results.sort(key=lambda x: x.get("position", 0.0))
        return results

    def get_neighbor_chunks(self, doc_id: str, position: float, window: float = 0.05) -> list[dict]:
        """Fetch chunks near a given position in a document."""
        low = max(0.0, float(position) - window)
        high = min(1.0, float(position) + window)
        doc_filter = build_eq_filter("doc_id", doc_id)
        filter_expr = f"{doc_filter} and position >= {low} and position <= {high}"

        results = self._client.query(
            collection_name=self.collection_name,
            filter=filter_expr,
            output_fields=[
                "content",
                "source_file",
                "file_type",
                "page_number",
                "section",
                "doc_id",
                "position",
                "chunk_total",
            ],
            limit=5,
        )
        results.sort(key=lambda x: x.get("position", 0.0))
        return results

    def get_collection_stats(self) -> dict:
        if not self._client.has_collection(self.collection_name):
            return {"exists": False}
        stats = self._client.get_collection_stats(self.collection_name)
        return {
            "exists": True,
            "name": self.collection_name,
            "num_entities": stats.get("row_count", 0),
        }

    def delete_collection(self) -> None:
        if self._client.has_collection(self.collection_name):
            self._client.drop_collection(self.collection_name)
            logger.info(f"Deleted collection '{self.collection_name}'")

    def reset_collection(self) -> None:
        self.delete_collection()
        self._ensure_collection()
        logger.info(f"Collection '{self.collection_name}' reset")


# --------------------------------------------------------------------------
# Thread-safe DB handle singleton (never stores API keys)
# --------------------------------------------------------------------------

_client: Optional[MilvusClient] = None
_client_lock = threading.Lock()


def get_milvus_client(db_path: Optional[str] = None) -> MilvusClient:
    """Get or lazily initialize the shared Milvus Lite client."""
    global _client
    with _client_lock:
        if _client is None:
            _client = MilvusClient(db_path=db_path)
        return _client


def reset_milvus_client() -> None:
    """Drop and recreate the collection on the shared Milvus Lite client."""
    global _client
    with _client_lock:
        if _client is None:
            _client = MilvusClient()
        _client.reset_collection()

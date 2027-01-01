"""
Agent Orchestrator

Coordinates Router, Retriever, Generator, and Doc Registry.
Supports both blocking and streaming response modes with single-pass retrieval.
"""

import os
from dataclasses import dataclass, field
from typing import Generator, Optional

from agents.generator import (
    generate_clarification_request,
    generate_comparison,
    generate_direct_response,
    generate_response,
    generate_summary,
    generate_synthesis,
    stream_comparison,
    stream_direct_response,
    stream_response,
    stream_summary,
    stream_synthesis,
)
from agents.retriever import (
    Citation,
    RetrievalResult,
    build_context,
    retrieve_broad,
    retrieve_for_comparison,
    retrieve_for_multiple_queries,
    retrieve_for_summary,
    retrieve_with_neighbors,
)
from agents.router import QueryIntent, route_query
from logger import get_logger
from vectordb.doc_registry import (
    DocMeta,
    find_doc_for_query,
    register_document,
)
from vectordb.doc_registry import list_documents as list_registered_docs

logger = get_logger("Orchestrator")


@dataclass
class QueryResult:
    """Complete result of processing a user query."""

    query: str
    intent: QueryIntent
    response: str
    citations: list[Citation]
    sub_queries: Optional[list[str]] = None


@dataclass
class StreamContext:
    """Context emitted alongside a token stream."""

    intent: QueryIntent
    citations: list[Citation]
    sub_queries: Optional[list[str]] = None


@dataclass
class _ResolvedQuery:
    """Internal result of routing + single-pass retrieval."""

    intent: QueryIntent
    queries: list[str]
    concepts: list[str]
    results: list[RetrievalResult] = field(default_factory=list)
    context: str = ""
    citations: list[Citation] = field(default_factory=list)
    doc_meta: Optional[DocMeta] = None
    context_a: str = ""
    context_b: str = ""
    citations_a: list[Citation] = field(default_factory=list)
    citations_b: list[Citation] = field(default_factory=list)


def _resolve(
    query: str,
    top_k: int,
    api_key: Optional[str],
    metrics,
) -> _ResolvedQuery:
    """Route the query and execute only the retrieval strategy needed for its intent."""
    if metrics is not None:
        metrics.record_query()

    has_documents = bool(list_registered_docs())
    intent, queries, concepts = route_query(
        query, api_key=api_key, metrics=metrics, has_documents=has_documents
    )
    resolved = _ResolvedQuery(intent=intent, queries=queries, concepts=concepts)

    if intent in (QueryIntent.CLARIFY, QueryIntent.DIRECT):
        return resolved

    if intent == QueryIntent.SUMMARY:
        doc_meta = find_doc_for_query(query)
        resolved.doc_meta = doc_meta
        if doc_meta:
            resolved.results = retrieve_for_summary(doc_meta.doc_id)
            source_files = sorted({r.source_file for r in resolved.results})
            resolved.citations = [
                Citation(
                    source_file=filename,
                    page_number=None,
                    section=None,
                    excerpt="Full document",
                )
                for filename in source_files
            ]
        else:
            resolved.results = retrieve_broad(query, api_key=api_key, metrics=metrics)
            if resolved.results:
                resolved.context, resolved.citations = build_context(resolved.results)
        return resolved

    if intent == QueryIntent.COMPARISON and len(concepts) >= 2:
        results_a, results_b = retrieve_for_comparison(
            concepts[0], concepts[1], api_key=api_key, metrics=metrics
        )
        resolved.context_a, resolved.citations_a = build_context(results_a)
        resolved.context_b, resolved.citations_b = build_context(results_b)
        resolved.citations = resolved.citations_a + resolved.citations_b
        return resolved

    if intent == QueryIntent.SYNTHESIS:
        resolved.results = retrieve_broad(query, api_key=api_key, metrics=metrics)
        if resolved.results:
            resolved.context, resolved.citations = build_context(resolved.results)
        return resolved

    # RETRIEVAL (default, and fallback when comparison has < 2 concepts)
    if len(queries) > 1:
        resolved.results = retrieve_for_multiple_queries(
            queries, top_k_per_query=5, api_key=api_key, metrics=metrics
        )
    else:
        resolved.results = retrieve_with_neighbors(
            query, top_k=top_k, api_key=api_key, metrics=metrics
        )

    if resolved.results:
        resolved.context, resolved.citations = build_context(resolved.results)
    return resolved


def process_query(
    query: str,
    top_k: int = 10,
    api_key: Optional[str] = None,
    metrics=None,
    chat_history: Optional[list[dict]] = None,
) -> QueryResult:
    """Process a query end-to-end (blocking)."""
    resolved = _resolve(query, top_k, api_key, metrics)
    sub_queries = resolved.queries if len(resolved.queries) > 1 else None

    if resolved.intent == QueryIntent.CLARIFY:
        return QueryResult(
            query=query,
            intent=resolved.intent,
            response=generate_clarification_request(query),
            citations=[],
        )

    if resolved.intent == QueryIntent.DIRECT:
        r = generate_direct_response(query, api_key=api_key, metrics=metrics)
        return QueryResult(
            query=query, intent=resolved.intent, response=r.full_response, citations=[]
        )

    if resolved.intent == QueryIntent.SUMMARY:
        if not resolved.results:
            return _no_results(query, resolved.intent)
        r = generate_summary(
            resolved.results,
            doc_summary=resolved.doc_meta.summary if resolved.doc_meta else "",
            query=query,
            api_key=api_key,
            metrics=metrics,
        )
        return QueryResult(
            query=query,
            intent=resolved.intent,
            response=r.full_response,
            citations=r.citations,
        )

    if resolved.intent == QueryIntent.COMPARISON and len(resolved.concepts) >= 2:
        if not resolved.context_a.strip() and not resolved.context_b.strip():
            return _no_results(query, resolved.intent)
        r = generate_comparison(
            resolved.context_a,
            resolved.context_b,
            resolved.citations_a,
            resolved.citations_b,
            resolved.concepts[0],
            resolved.concepts[1],
            query,
            api_key=api_key,
            metrics=metrics,
        )
        return QueryResult(
            query=query,
            intent=resolved.intent,
            response=r.full_response,
            citations=r.citations,
        )

    if resolved.intent == QueryIntent.SYNTHESIS:
        if not resolved.results:
            return _no_results(query, resolved.intent)
        r = generate_synthesis(
            resolved.context,
            resolved.citations,
            query,
            chat_history=chat_history,
            api_key=api_key,
            metrics=metrics,
        )
        return QueryResult(
            query=query,
            intent=resolved.intent,
            response=r.full_response,
            citations=r.citations,
        )

    if not resolved.results:
        return _no_results(query, resolved.intent, sub_queries)
    r = generate_response(
        query=query,
        context=resolved.context,
        citations=resolved.citations,
        chat_history=chat_history,
        api_key=api_key,
        metrics=metrics,
    )
    return QueryResult(
        query=query,
        intent=resolved.intent,
        response=r.full_response,
        citations=r.citations,
        sub_queries=sub_queries,
    )


def process_query_stream(
    query: str,
    top_k: int = 10,
    api_key: Optional[str] = None,
    metrics=None,
    chat_history: Optional[list[dict]] = None,
) -> tuple[StreamContext, Generator[str, None, None]]:
    """Process a query with streaming. Returns ``(stream_context, token_generator)``."""
    resolved = _resolve(query, top_k, api_key, metrics)
    sctx = StreamContext(
        intent=resolved.intent,
        citations=resolved.citations,
        sub_queries=resolved.queries if len(resolved.queries) > 1 else None,
    )

    if resolved.intent == QueryIntent.CLARIFY:

        def _clarify() -> Generator[str, None, None]:
            yield generate_clarification_request(query)

        return sctx, _clarify()

    if resolved.intent == QueryIntent.DIRECT:
        return sctx, stream_direct_response(query, api_key=api_key, metrics=metrics)

    if resolved.intent == QueryIntent.SUMMARY:
        if not resolved.results:
            return sctx, _yield_no_results()
        return sctx, stream_summary(
            resolved.results,
            doc_summary=resolved.doc_meta.summary if resolved.doc_meta else "",
            query=query,
            api_key=api_key,
            metrics=metrics,
        )

    if resolved.intent == QueryIntent.COMPARISON and len(resolved.concepts) >= 2:
        if not resolved.context_a.strip() and not resolved.context_b.strip():
            return sctx, _yield_no_results()
        return sctx, stream_comparison(
            resolved.context_a,
            resolved.context_b,
            resolved.concepts[0],
            resolved.concepts[1],
            query,
            api_key=api_key,
            metrics=metrics,
        )

    if resolved.intent == QueryIntent.SYNTHESIS:
        if not resolved.results:
            return sctx, _yield_no_results()
        return sctx, stream_synthesis(
            resolved.context,
            query,
            chat_history=chat_history,
            api_key=api_key,
            metrics=metrics,
        )

    if not resolved.results:
        return sctx, _yield_no_results()
    return sctx, stream_response(
        query=query,
        context=resolved.context,
        citations=resolved.citations,
        chat_history=chat_history,
        api_key=api_key,
        metrics=metrics,
    )


def _yield_no_results() -> Generator[str, None, None]:
    yield (
        "I couldn't find relevant information in the documents. "
        "Please try rephrasing or check if the documents have been uploaded."
    )


def _no_results(
    query: str, intent: QueryIntent, queries: Optional[list[str]] = None
) -> QueryResult:
    return QueryResult(
        query=query,
        intent=intent,
        response=(
            "I couldn't find relevant information in the documents. "
            "Please try rephrasing or check if the documents have been uploaded."
        ),
        citations=[],
        sub_queries=queries,
    )


# ------------------------------------------------------------------
# Document Ingestion
# ------------------------------------------------------------------


def ingest_document(file_path: str, api_key: Optional[str] = None, metrics=None) -> dict:
    """Ingest a document: load -> chunk -> register -> embed -> store."""
    from ingestion.chunker import chunk_documents
    from ingestion.loader import load_document
    from vectordb.milvus_client import get_milvus_client

    doc_chunks = load_document(file_path)
    text_chunks = chunk_documents(doc_chunks)

    filename = os.path.basename(file_path)
    full_text = "\n\n".join(c.content for c in doc_chunks)

    doc_meta = register_document(
        filename=filename,
        full_text=full_text,
        chunk_count=len(text_chunks),
        api_key=api_key,
        metrics=metrics,
    )

    client = get_milvus_client()
    num_inserted = client.insert_chunks(
        text_chunks, doc_id=doc_meta.doc_id, api_key=api_key, metrics=metrics
    )

    if metrics is not None:
        metrics.record_upload()

    return {
        "file": file_path,
        "filename": filename,
        "doc_id": doc_meta.doc_id,
        "summary": doc_meta.summary,
        "topics": doc_meta.topics,
        "chunks_created": len(text_chunks),
        "chunks_inserted": num_inserted,
    }

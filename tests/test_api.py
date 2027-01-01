"""API tests using FastAPI TestClient with mocked LLM and Milvus layers."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import api
from agents.orchestrator import QueryResult, StreamContext
from agents.retriever import Citation
from agents.router import QueryIntent
from config import config

VALID_GEMINI_KEY = "AIza" + "X" * 35


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(api, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 1024)
    monkeypatch.setattr(config, "rag_api_key", "")
    monkeypatch.setattr(config, "google_api_key", "")
    return TestClient(api.app)


def test_health_endpoint_is_public(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_cors_never_uses_wildcard_with_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "allowed_origins", ["*"])
    wildcard_app = api.create_app()
    cors_mw = [m for m in wildcard_app.user_middleware if m.cls.__name__ == "CORSMiddleware"][0]
    assert cors_mw.kwargs["allow_credentials"] is False

    monkeypatch.setattr(config, "allowed_origins", ["http://localhost:8501"])
    local_app = api.create_app()
    cors_mw = [m for m in local_app.user_middleware if m.cls.__name__ == "CORSMiddleware"][0]
    assert cors_mw.kwargs["allow_credentials"] is True


def test_optional_rag_api_key_middleware(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Open when unset
    assert client.get("/documents").status_code == 200

    # Enforced when RAG_API_KEY is configured
    monkeypatch.setattr(config, "rag_api_key", "server-secret-token")
    assert client.get("/").status_code == 200
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers={"X-RAG-API-Key": "wrong"}).status_code == 401
    assert (
        client.get("/documents", headers={"X-RAG-API-Key": "server-secret-token"}).status_code
        == 200
    )
    assert (
        client.get(
            "/documents", headers={"Authorization": "Bearer server-secret-token"}
        ).status_code
        == 200
    )


def test_query_requires_valid_gemini_key_and_returns_response(client: TestClient) -> None:
    assert client.post("/query", json={"query": "LOTO?"}).status_code == 401
    assert (
        client.post("/query", json={"query": "LOTO?"}, headers={"X-API-Key": "bad"}).status_code
        == 401
    )

    mocked_result = QueryResult(
        query="LOTO?",
        intent=QueryIntent.RETRIEVAL,
        response="Lock out power first.",
        citations=[
            Citation(
                source_file="loto.pdf",
                page_number=2,
                section="Procedure",
                excerpt="Lock out power",
            )
        ],
    )
    with patch("api.process_query", return_value=mocked_result):
        resp = client.post(
            "/query",
            json={"query": "LOTO?", "top_k": 5},
            headers={"X-API-Key": VALID_GEMINI_KEY},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "retrieval"
    assert body["citations"][0]["source_file"] == "loto.pdf"


def test_query_stream_emits_meta_token_and_done_sse_events(client: TestClient) -> None:
    sctx = StreamContext(
        intent=QueryIntent.RETRIEVAL,
        citations=[
            Citation(
                source_file="manual.pdf",
                page_number=1,
                section="Intro",
                excerpt="Pump overview",
            )
        ],
        sub_queries=None,
    )

    def _tokens():
        yield "Lock "
        yield "out."

    with patch("api.process_query_stream", return_value=(sctx, _tokens())):
        resp = client.post(
            "/query/stream",
            json={"query": "How do I start?"},
            headers={"X-API-Key": VALID_GEMINI_KEY},
        )

    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    raw_text = resp.text
    assert "event: meta" in raw_text
    assert "event: token" in raw_text
    assert "data: Lock " in raw_text
    assert "data: out." in raw_text
    assert "event: done" in raw_text
    assert "data: [DONE]" in raw_text
    meta_line = [line for line in raw_text.splitlines() if line.startswith("data: {")][0]
    meta = json.loads(meta_line.removeprefix("data: "))
    assert meta["intent"] == "retrieval"
    assert meta["citations"][0]["source_file"] == "manual.pdf"


def test_ingest_validates_extension_size_and_path_traversal(client: TestClient) -> None:
    headers = {"X-API-Key": VALID_GEMINI_KEY}

    bad_ext = client.post(
        "/ingest",
        files={"file": ("script.sh", b"echo hi", "text/plain")},
        headers=headers,
    )
    assert bad_ext.status_code == 400

    legacy_xls = client.post(
        "/ingest",
        files={"file": ("legacy.xls", b"fake xls", "application/vnd.ms-excel")},
        headers=headers,
    )
    assert legacy_xls.status_code == 400
    assert ".xls" in legacy_xls.json()["detail"]
    assert ".xlsx" in legacy_xls.json()["detail"]

    oversized = client.post(
        "/ingest",
        files={"file": ("big.txt", b"a" * 2048, "text/plain")},
        headers=headers,
    )
    assert oversized.status_code == 413

    with patch(
        "api.ingest_document",
        return_value={"chunks_inserted": 2, "summary": "Test doc", "topics": "pump"},
    ) as mock_ingest:
        resp = client.post(
            "/ingest",
            files={"file": ("../../safe.txt", b"Pump notes", "text/plain")},
            headers=headers,
        )

    assert resp.status_code == 200
    assert resp.json()["filename"] == "safe.txt"
    saved_path = Path(mock_ingest.call_args.args[0])
    assert saved_path.parent.resolve() == api.UPLOAD_DIR.resolve()
    assert saved_path.name == "safe.txt"


def test_reset_clears_collection_registry_and_uploads(client: TestClient) -> None:
    uploaded = api.UPLOAD_DIR / "note.txt"
    uploaded.write_text("hello", encoding="utf-8")
    fake_milvus = MagicMock()

    with (
        patch("api.get_milvus_client", return_value=fake_milvus),
        patch("api.clear_registry") as mock_clear,
    ):
        resp = client.delete("/reset")

    assert resp.status_code == 200
    fake_milvus.delete_collection.assert_called_once()
    mock_clear.assert_called_once()
    assert not uploaded.exists()


def test_query_stream_emits_error_event_instead_of_dropping(client: TestClient) -> None:
    headers = {"X-API-Key": VALID_GEMINI_KEY}

    # Failure during route/retrieve setup
    with patch("api.process_query_stream", side_effect=RuntimeError("boom secret")):
        resp = client.post("/query/stream", json={"query": "Status?"}, headers=headers)
    assert resp.status_code == 200
    assert "event: error" in resp.text
    assert "Internal streaming error." in resp.text
    assert "boom secret" not in resp.text
    assert "event: done" not in resp.text

    # ValueError exposes safe validation detail
    with patch("api.process_query_stream", side_effect=ValueError("Query cannot be empty.")):
        resp = client.post("/query/stream", json={"query": "Status?"}, headers=headers)
    assert resp.status_code == 200
    assert "event: error" in resp.text
    assert "Query cannot be empty." in resp.text
    assert "event: done" not in resp.text

    # Failure mid-stream after meta + partial token
    sctx = StreamContext(intent=QueryIntent.RETRIEVAL, citations=[], sub_queries=None)

    def _failing_tokens():
        yield "Partial "
        raise RuntimeError("upstream reset")

    with patch("api.process_query_stream", return_value=(sctx, _failing_tokens())):
        resp = client.post("/query/stream", json={"query": "Status?"}, headers=headers)
    assert resp.status_code == 200
    assert "event: meta" in resp.text
    assert "data: Partial " in resp.text
    assert "event: error" in resp.text
    assert "Internal streaming error." in resp.text
    assert "upstream reset" not in resp.text
    assert "event: done" not in resp.text

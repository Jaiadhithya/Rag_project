"""FastAPI REST and SSE streaming tests using a deterministic fake Ollama client."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.rag_service import RAGService
from backend.vector_store import VectorStore


class FakeOllamaClient:
    """Deterministic local fake for fast API unit tests."""

    async def list_models(self) -> list[dict[str, Any]]:
        return [
            {"name": "qwen2.5-coder:7b"},
            {"name": "nomic-embed-text:latest"},
        ]

    async def embed_texts(self, texts: list[str], model: str, *, is_query: bool = False) -> list[list[float]]:
        vectors: list[list[float]] = []
        for t in texts:
            low = t.lower()
            vectors.append(
                [
                    1.0 if ("pto" in low or "vacation" in low or "sabbatical" in low) else 0.05,
                    1.0 if ("rate limit" in low or "api" in low or "webhook" in low) else 0.05,
                    1.0 if ("chroma" in low or "cosine" in low or "ollama" in low) else 0.05,
                ]
            )
        return vectors

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.2,
    ) -> AsyncIterator[str]:
        yield "Based on the retrieved context [1], "
        yield "employees receive 24 days of PTO."


def _make_client(tmp_path: Path) -> TestClient:
    cfg = Settings(chroma_dir=tmp_path / "chroma")
    store = VectorStore(persist_dir=cfg.chroma_dir, collection_name="api_test")
    service = RAGService(vector_store=store, ollama=FakeOllamaClient(), cfg=cfg)  # type: ignore[arg-type]
    app = create_app(rag_service=service, cfg=cfg, auto_seed=False)
    return TestClient(app)


def test_health_and_frontend_index(tmp_path: Path):
    client = _make_client(tmp_path)

    home = client.get("/")
    assert home.status_code == 200
    assert "Folio" in home.text

    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ready"
    assert data["chat_model_ready"] is True
    assert data["embed_model_ready"] is True
    assert data["document_count"] == 0


def test_upload_note_inspect_chat_and_delete(tmp_path: Path):
    client = _make_client(tmp_path)

    # 1. Upload a markdown file
    upload = client.post(
        "/api/documents/upload",
        files=[("files", ("handbook.md", b"Meridian gives 24 days PTO and a 5-week sabbatical.", "text/markdown"))],
    )
    assert upload.status_code == 200
    up_data = upload.json()
    assert up_data["document_count"] == 1
    doc_id = up_data["ingested"][0]["document"]["doc_id"]

    # 2. Add a pasted text note
    note = client.post(
        "/api/documents/note",
        json={"title": "API Limits", "content": "Atlas API rate limit is 120 requests per minute on Starter."},
    )
    assert note.status_code == 200
    assert note.json()["document_count"] == 2

    # 3. Inspect chunks of uploaded document
    chunks_resp = client.get(f"/api/documents/{doc_id}/chunks")
    assert chunks_resp.status_code == 200
    assert len(chunks_resp.json()["chunks"]) == 1

    # 4. Stream a RAG chat answer and parse SSE events
    chat_resp = client.post(
        "/api/chat",
        json={"question": "How many days of PTO do employees get?", "top_k": 2},
    )
    assert chat_resp.status_code == 200
    events: list[tuple[str, dict[str, Any]]] = []
    for frame in chat_resp.text.strip().split("\n\n"):
        ev_name = ""
        ev_data = ""
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                ev_data = line[5:].strip()
        if ev_name and ev_data:
            events.append((ev_name, json.loads(ev_data)))

    names = [e[0] for e in events]
    assert names[0] == "retrieval"
    assert "token" in names
    assert names[-1] == "done"

    retrieval_payload = events[0][1]
    assert retrieval_payload["sources"][0]["source"] == "handbook.md"
    assert retrieval_payload["sources"][0]["similarity"] > 0.9

    full_text = "".join(e[1]["delta"] for e in events if e[0] == "token")
    assert "24 days of PTO" in full_text

    # 5. Reject unsupported file upload cleanly
    bad_upload = client.post(
        "/api/documents/upload",
        files=[("files", ("malware.exe", b"MZ\x90\x00", "application/octet-stream"))],
    )
    assert bad_upload.status_code == 400

    # 6. Delete single document and verify count
    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["document_count"] == 1

    # 7. Clear remaining documents
    clear_resp = client.delete("/api/documents")
    assert clear_resp.status_code == 200
    assert clear_resp.json()["document_count"] == 0

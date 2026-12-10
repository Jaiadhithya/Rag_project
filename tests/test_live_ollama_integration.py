"""Live end-to-end integration test against local Ollama (nomic-embed-text + qwen2.5-coder:7b)."""

from pathlib import Path

import pytest

from backend.config import Settings
from backend.ollama_client import OllamaClient
from backend.rag_service import RAGService
from backend.vector_store import VectorStore


@pytest.mark.asyncio
async def test_live_ollama_rag_pipeline_end_to_end(tmp_path: Path):
    cfg = Settings(chroma_dir=tmp_path / "live_chroma")
    store = VectorStore(persist_dir=cfg.chroma_dir, collection_name="live_e2e")
    service = RAGService(vector_store=store, ollama=OllamaClient(cfg.ollama_base_url), cfg=cfg)

    health = await service.health()
    assert health["ollama_connected"] is True, "Local Ollama server must be running"
    assert health["embed_model_ready"] is True, "nomic-embed-text must be installed"
    assert health["chat_model_ready"] is True, "qwen2.5-coder:7b must be installed"

    # Ingest all 3 sample docs (.md, .txt, .pdf) using real nomic-embed-text embeddings
    loaded = await service.load_sample_documents()
    assert len(loaded) == 3
    assert all(item["metrics"]["embedding_dimensions"] == 768 for item in loaded)

    # Query against Meridian Handbook and verify both retrieval accuracy and streamed LLM answer
    events = []
    async for ev, data in service.stream_answer(
        question="How many days of unused PTO can roll over at Meridian Labs?",
        top_k=3,
    ):
        events.append((ev, data))

    retrieval = next(d for ev, d in events if ev == "retrieval")
    assert len(retrieval["sources"]) == 3
    assert retrieval["sources"][0]["source"] == "meridian_handbook.md"
    assert retrieval["sources"][0]["similarity"] > 0.55

    answer = "".join(d["delta"] for ev, d in events if ev == "token")
    assert "8" in answer, f"Expected answer to cite 8 rollover days, got: {answer}"

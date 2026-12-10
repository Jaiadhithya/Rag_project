"""Configuration for the local Ollama + ChromaDB RAG pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    chat_model: str = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5-coder:7b")
    embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    chroma_dir: Path = Path(os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db")))
    collection_name: str = os.getenv("CHROMA_COLLECTION", "rag_documents")
    sample_docs_dir: Path = BASE_DIR / "sample_docs"
    frontend_dir: Path = BASE_DIR / "frontend"
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "650"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "110"))
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", "4"))
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))  # 15 MB


settings = Settings()

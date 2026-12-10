"""RAG pipeline orchestration: ingest, retrieve, prompt assembly, and streaming answers."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from backend.chunker import SUPPORTED_EXTENSIONS, chunk_document
from backend.config import Settings, settings as default_settings
from backend.ollama_client import OllamaClient, OllamaError
from backend.vector_store import DocumentSummary, RetrievedChunk, VectorStore

SYSTEM_PROMPT = """You are Folio, a precise local knowledge assistant answering questions strictly from retrieved document excerpts.

Rules:
1. Ground your answer in the provided Context excerpts. Cite supporting excerpts inline using bracketed numbers like [1] or [2].
2. If the Context does not contain enough information to answer the question, state clearly what is missing instead of inventing facts.
3. Keep answers clear, direct, and well-structured. Use short bullet lists or code blocks when they make technical details easier to scan.
4. Never fabricate citations, policy numbers, dates, or quotes that do not appear in the Context."""


class RAGService:
    def __init__(
        self,
        vector_store: VectorStore | None = None,
        ollama: OllamaClient | None = None,
        cfg: Settings = default_settings,
    ) -> None:
        self.cfg = cfg
        self.vector_store = vector_store or VectorStore(cfg.chroma_dir, cfg.collection_name)
        self.ollama = ollama or OllamaClient(cfg.ollama_base_url)

    async def health(self) -> dict[str, Any]:
        """Inspect Ollama availability, installed models, and vector DB metrics."""
        db_stats = self.vector_store.stats()
        ollama_connected = False
        installed_models: list[str] = []
        chat_models: list[str] = []
        error_msg: str | None = None

        try:
            models_raw = await self.ollama.list_models()
            ollama_connected = True
            installed_models = [str(m.get("name", "")) for m in models_raw if m.get("name")]
            chat_models = [m for m in installed_models if "embed" not in m.lower()]
        except OllamaError as exc:
            error_msg = str(exc)

        embed_ready = any(
            m == self.cfg.embed_model or m.startswith(f"{self.cfg.embed_model}:")
            for m in installed_models
        )
        chat_ready = any(
            m == self.cfg.chat_model or m.startswith(f"{self.cfg.chat_model}:")
            for m in installed_models
        )

        return {
            "status": "ready" if (ollama_connected and embed_ready and chat_ready) else "degraded",
            "ollama_connected": ollama_connected,
            "ollama_url": self.cfg.ollama_base_url,
            "chat_model": self.cfg.chat_model,
            "embed_model": self.cfg.embed_model,
            "chat_model_ready": chat_ready,
            "embed_model_ready": embed_ready,
            "available_chat_models": chat_models,
            "installed_models": installed_models,
            "error": error_msg,
            **db_stats,
        }

    async def ingest_bytes(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        """Parse, chunk, embed via Ollama, and store a document in ChromaDB."""
        t0 = time.perf_counter()
        chunks = chunk_document(
            filename=filename,
            raw_bytes=raw_bytes,
            chunk_size=self.cfg.chunk_size,
            chunk_overlap=self.cfg.chunk_overlap,
        )
        t_chunk = time.perf_counter()

        texts = [c.text for c in chunks]
        embeddings = await self.ollama.embed_texts(texts, model=self.cfg.embed_model, is_query=False)
        t_embed = time.perf_counter()

        summary: DocumentSummary = self.vector_store.upsert_document(
            filename=filename,
            chunks=chunks,
            embeddings=embeddings,
        )
        t_store = time.perf_counter()

        return {
            "document": asdict(summary),
            "metrics": {
                "chunk_ms": round((t_chunk - t0) * 1000, 1),
                "embed_ms": round((t_embed - t_chunk) * 1000, 1),
                "store_ms": round((t_store - t_embed) * 1000, 1),
                "total_ms": round((t_store - t0) * 1000, 1),
                "embedding_dimensions": len(embeddings[0]) if embeddings else 0,
            },
        }

    async def ingest_note(self, title: str, content: str) -> dict[str, Any]:
        """Store a pasted/typed text note as a Markdown document in ChromaDB."""
        clean_title = title.strip() or "Untitled Note"
        safe_name = "".join(ch if (ch.isalnum() or ch in " ._-") else "-" for ch in clean_title).strip()
        if not safe_name:
            safe_name = "note"
        if not Path(safe_name).suffix.lower() in SUPPORTED_EXTENSIONS:
            safe_name = f"{safe_name}.md"
        payload = f"# {clean_title}\n\n{content.strip()}\n".encode("utf-8")
        return await self.ingest_bytes(safe_name, payload)

    async def load_sample_documents(self) -> list[dict[str, Any]]:
        """Ingest all supported files from sample_docs/."""
        sample_dir = self.cfg.sample_docs_dir
        if not sample_dir.exists():
            return []

        results: list[dict[str, Any]] = []
        for path in sorted(sample_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                res = await self.ingest_bytes(path.name, path.read_bytes())
                results.append(res)
        return results

    @staticmethod
    def build_messages(
        question: str,
        sources: list[RetrievedChunk],
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        """Assemble system instructions, recent conversation history, retrieved context, and user question."""
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Include up to last 4 conversation turns for natural follow-up questions
        if history:
            for turn in history[-6:]:
                role = turn.get("role", "")
                content = (turn.get("content") or "").strip()
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})

        if sources:
            context_blocks: list[str] = []
            for idx, src in enumerate(sources, start=1):
                loc = f"{src.source} (page {src.page})" if src.page else f"{src.source} (chunk #{src.chunk_index + 1})"
                context_blocks.append(f"[{idx}] Source: {loc} | Similarity: {src.similarity:.2f}\n{src.text}")
            context_text = "\n\n---\n\n".join(context_blocks)
            user_prompt = (
                f"Context excerpts from the vector database:\n\n{context_text}\n\n"
                f"Question:\n{question.strip()}\n\n"
                "Answer using the Context above and cite sources with [1], [2], etc."
            )
        else:
            user_prompt = (
                "The vector database currently contains no indexed documents matching this query.\n\n"
                f"Question:\n{question.strip()}\n\n"
                "Inform the user clearly that no documents are indexed yet and invite them to upload files or load the sample documents."
            )

        messages.append({"role": "user", "content": user_prompt})
        return messages

    async def stream_answer(
        self,
        question: str,
        top_k: int | None = None,
        model: str | None = None,
        history: list[dict[str, str]] | None = None,
        doc_ids: list[str] | None = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Run the full RAG pipeline and yield structured SSE events: retrieval -> token* -> done."""
        k = max(1, min(top_k or self.cfg.default_top_k, 12))
        chat_model = (model or self.cfg.chat_model).strip() or self.cfg.chat_model

        # Step 1: Embed the user's question
        t0 = time.perf_counter()
        db_stats = self.vector_store.stats()
        sources: list[RetrievedChunk] = []
        embed_ms = 0.0
        search_ms = 0.0

        if db_stats["chunk_count"] > 0:
            q_vectors = await self.ollama.embed_texts(
                [question.strip()],
                model=self.cfg.embed_model,
                is_query=True,
            )
            t1 = time.perf_counter()
            embed_ms = round((t1 - t0) * 1000, 1)

            # Step 2: Cosine similarity search in ChromaDB
            sources = self.vector_store.query(
                query_embedding=q_vectors[0],
                top_k=k,
                doc_ids=doc_ids or None,
            )
            t2 = time.perf_counter()
            search_ms = round((t2 - t1) * 1000, 1)

        yield (
            "retrieval",
            {
                "sources": [
                    {
                        "rank": idx,
                        "chunk_id": s.chunk_id,
                        "doc_id": s.doc_id,
                        "source": s.source,
                        "page": s.page,
                        "chunk_index": s.chunk_index,
                        "similarity": s.similarity,
                        "distance": s.distance,
                        "text": s.text,
                    }
                    for idx, s in enumerate(sources, start=1)
                ],
                "metrics": {
                    "embed_ms": embed_ms,
                    "search_ms": search_ms,
                    "top_k": k,
                    "total_chunks_searched": db_stats["chunk_count"],
                },
                "model": chat_model,
            },
        )

        # Step 3: Assemble prompt and stream answer from local Ollama
        messages = self.build_messages(question=question, sources=sources, history=history)
        t_gen_start = time.perf_counter()
        token_count = 0

        async for token in self.ollama.stream_chat(messages=messages, model=chat_model):
            token_count += 1
            yield ("token", {"delta": token})

        generate_ms = round((time.perf_counter() - t_gen_start) * 1000, 1)
        yield (
            "done",
            {
                "metrics": {
                    "embed_ms": embed_ms,
                    "search_ms": search_ms,
                    "generate_ms": generate_ms,
                    "total_ms": round(embed_ms + search_ms + generate_ms, 1),
                    "stream_chunks": token_count,
                }
            },
        )

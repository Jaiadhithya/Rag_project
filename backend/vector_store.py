"""Persistent ChromaDB vector store configured for cosine similarity."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb

from backend.chunker import TextChunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    source: str
    doc_id: str
    chunk_index: int
    page: int | None
    similarity: float
    distance: float


@dataclass(frozen=True)
class DocumentSummary:
    doc_id: str
    filename: str
    file_type: str
    chunk_count: int
    char_count: int
    uploaded_at: str


class VectorStore:
    def __init__(self, persist_dir: Path, collection_name: str = "rag_documents") -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def make_doc_id(filename: str) -> str:
        """Deterministic ID per normalized filename so re-uploads replace cleanly."""
        normalized = filename.strip().lower().encode("utf-8")
        return hashlib.sha256(normalized).hexdigest()[:16]

    def upsert_document(
        self,
        filename: str,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> DocumentSummary:
        """Replace any existing chunks for filename and insert the new embedded chunks."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have identical length")
        if not chunks:
            raise ValueError("Cannot store a document with zero chunks")

        doc_id = self.make_doc_id(filename)
        # Remove prior chunks for the same filename so re-uploads never leave stale chunks
        self.delete_document(doc_id)

        uploaded_at = datetime.now(timezone.utc).isoformat()
        file_type = Path(filename).suffix.lower().lstrip(".") or "txt"
        total_chars = sum(len(c.text) for c in chunks)

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for chunk in chunks:
            ids.append(f"{doc_id}::chunk::{chunk.chunk_index}")
            documents.append(chunk.text)
            meta: dict[str, Any] = {
                "doc_id": doc_id,
                "filename": filename,
                "file_type": file_type,
                "chunk_index": chunk.chunk_index,
                "uploaded_at": uploaded_at,
                "char_count": len(chunk.text),
            }
            if chunk.page is not None:
                meta["page"] = chunk.page
            metadatas.append(meta)

        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return DocumentSummary(
            doc_id=doc_id,
            filename=filename,
            file_type=file_type,
            chunk_count=len(chunks),
            char_count=total_chars,
            uploaded_at=uploaded_at,
        )

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Find the top_k most similar chunks by cosine similarity."""
        total = self._collection.count()
        if total == 0:
            return []

        n_results = max(1, min(top_k, total))
        where_filter: dict[str, Any] | None = None
        if doc_ids:
            if len(doc_ids) == 1:
                where_filter = {"doc_id": doc_ids[0]}
            else:
                where_filter = {"doc_id": {"$in": doc_ids}}

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (results.get("ids") or [[]])[0]
        docs_list = (results.get("documents") or [[]])[0]
        metas_list = (results.get("metadatas") or [[]])[0]
        dists_list = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            distance = float(dist)
            # Chroma cosine distance = 1 - cosine_similarity (range 0..2)
            similarity = max(0.0, min(1.0, 1.0 - distance))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=text,
                    source=str(meta.get("filename", "unknown")),
                    doc_id=str(meta.get("doc_id", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    page=int(meta["page"]) if "page" in meta and meta["page"] is not None else None,
                    similarity=round(similarity, 4),
                    distance=round(distance, 4),
                )
            )
        return retrieved

    def list_documents(self) -> list[DocumentSummary]:
        """Aggregate chunk metadata into a sorted list of stored documents."""
        if self._collection.count() == 0:
            return []

        data = self._collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []

        grouped: dict[str, dict[str, Any]] = {}
        for meta in metadatas:
            doc_id = str(meta.get("doc_id", ""))
            if not doc_id:
                continue
            entry = grouped.get(doc_id)
            if entry is None:
                grouped[doc_id] = {
                    "doc_id": doc_id,
                    "filename": str(meta.get("filename", "untitled")),
                    "file_type": str(meta.get("file_type", "txt")),
                    "chunk_count": 1,
                    "char_count": int(meta.get("char_count", 0)),
                    "uploaded_at": str(meta.get("uploaded_at", "")),
                }
            else:
                entry["chunk_count"] += 1
                entry["char_count"] += int(meta.get("char_count", 0))
                ts = str(meta.get("uploaded_at", ""))
                if ts > entry["uploaded_at"]:
                    entry["uploaded_at"] = ts

        docs = [DocumentSummary(**v) for v in grouped.values()]
        docs.sort(key=lambda d: d.uploaded_at, reverse=True)
        return docs

    def get_document_chunks(self, doc_id: str) -> list[dict[str, Any]]:
        """Return ordered chunks for a specific stored document."""
        data = self._collection.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []

        items = []
        for cid, text, meta in zip(ids, docs, metas):
            items.append(
                {
                    "chunk_id": cid,
                    "text": text,
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "page": meta.get("page"),
                    "source": meta.get("filename", "unknown"),
                }
            )
        items.sort(key=lambda x: x["chunk_index"])
        return items

    def delete_document(self, doc_id: str) -> int:
        """Delete all chunks belonging to doc_id. Returns count of deleted chunks."""
        existing = self._collection.get(where={"doc_id": doc_id}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0
        self._collection.delete(ids=ids)
        return len(ids)

    def clear_all(self) -> int:
        """Remove all documents from the collection."""
        count = self._collection.count()
        if count == 0:
            return 0
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._get_or_create_collection()
        return count

    def stats(self) -> dict[str, int]:
        docs = self.list_documents()
        return {
            "document_count": len(docs),
            "chunk_count": self._collection.count(),
        }

"""Tests for persistent ChromaDB cosine-similarity VectorStore."""

from pathlib import Path

from backend.chunker import TextChunk
from backend.vector_store import VectorStore


def test_cosine_similarity_ranking_and_persistence(tmp_path: Path):
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_cosine")

    chunks = [
        TextChunk(text="Alpha policies on PTO", chunk_index=0, source="handbook.md", page=None),
        TextChunk(text="Beta API rate limits", chunk_index=1, source="handbook.md", page=None),
    ]
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    summary = store.upsert_document("handbook.md", chunks, embeddings)
    assert summary.chunk_count == 2
    assert store.stats() == {"document_count": 1, "chunk_count": 2}

    # Query close to [1, 0, 0] -> Alpha chunk should rank #1 with similarity near 1.0
    hits = store.query(query_embedding=[0.98, 0.02, 0.0], top_k=2)
    assert len(hits) == 2
    assert hits[0].text == "Alpha policies on PTO"
    assert hits[0].similarity > 0.99
    assert hits[0].similarity > hits[1].similarity

    # Re-open from disk to prove persistence
    reopened = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_cosine")
    assert reopened.stats() == {"document_count": 1, "chunk_count": 2}


def test_reupload_replaces_existing_document_chunks(tmp_path: Path):
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_replace")

    store.upsert_document(
        "notes.txt",
        [
            TextChunk(text="old chunk 1", chunk_index=0, source="notes.txt"),
            TextChunk(text="old chunk 2", chunk_index=1, source="notes.txt"),
        ],
        [[1.0, 0.0], [0.0, 1.0]],
    )
    assert store.stats()["chunk_count"] == 2

    # Upload updated version with 1 chunk
    store.upsert_document(
        "notes.txt",
        [TextChunk(text="updated single chunk", chunk_index=0, source="notes.txt")],
        [[0.5, 0.5]],
    )
    assert store.stats() == {"document_count": 1, "chunk_count": 1}
    docs = store.list_documents()
    assert len(docs) == 1
    chunks = store.get_document_chunks(docs[0].doc_id)
    assert [c["text"] for c in chunks] == ["updated single chunk"]


def test_scoped_filter_and_delete(tmp_path: Path):
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_scope")

    doc_a = store.upsert_document(
        "doc_a.md",
        [TextChunk(text="Document A fact", chunk_index=0, source="doc_a.md")],
        [[1.0, 0.0]],
    )
    doc_b = store.upsert_document(
        "doc_b.md",
        [TextChunk(text="Document B fact", chunk_index=0, source="doc_b.md")],
        [[0.9, 0.1]],
    )

    # Filter strictly to doc_b even though doc_a is closer to [1, 0]
    hits = store.query(query_embedding=[1.0, 0.0], top_k=4, doc_ids=[doc_b.doc_id])
    assert len(hits) == 1
    assert hits[0].source == "doc_b.md"

    # Delete doc_a
    deleted = store.delete_document(doc_a.doc_id)
    assert deleted == 1
    assert store.stats() == {"document_count": 1, "chunk_count": 1}

    # Clear all
    cleared = store.clear_all()
    assert cleared == 1
    assert store.stats() == {"document_count": 0, "chunk_count": 0}

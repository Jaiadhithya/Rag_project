# Folio — Local RAG Workbench (Ollama + ChromaDB + FastAPI)

A completely local **Retrieval-Augmented Generation (RAG)** pipeline with a custom web interface for managing a persistent vector database and chatting with your local Ollama agent using verifiable, clickable source citations.

Zero cloud APIs, zero Docker required — embeddings, cosine similarity search, and LLM generation all run locally on your machine.

---

## Features

- **100% Local AI Stack:** Uses local **Ollama** for both embeddings (`nomic-embed-text`, 768 dimensions) and chat synthesis (`qwen2.5-coder:7b`, or any local Ollama chat model selectable in the UI).
- **Persistent Vector Database:** Uses **ChromaDB** stored locally on disk (`chroma_db/`) configured with cosine distance (`hnsw:space = cosine`).
- **Document Vault (UI + API):**
  - Drag-and-drop upload for `.pdf`, `.md`, and `.txt` files (preserving PDF page numbers).
  - **Paste Note** modal to embed and store raw Markdown/text notes directly into ChromaDB.
  - One-click **Load Samples** to index the 3 starter documents.
  - **Per-document scope filtering** (restrict retrieval to selected files or search the entire vault).
  - **Chunk Inspector** to view the exact text chunks stored in ChromaDB, plus clean single-file removal and clear-all.
- **Grounded Streaming Chat & Retrieval Inspector:**
  - Streams answers live over Server-Sent Events (`retrieval` → `token` → `done`).
  - Displays a live 3-stage pipeline telemetry strip (`Embed ms → Cosine Search ms → Synthesize s`).
  - Clickable inline citations (`[1]`, `[2]`) highlight the exact matching chunk and cosine similarity bar (`0.00–1.00`) in the Retrieval Inspector.
- **Responsive UI:** Works cleanly across desktop (`1536×864`, `1920×1080`) and mobile (`390×844`) viewports with slide-over drawers and keyboard shortcuts (`Ctrl+K` to focus composer, `Shift+Enter` for newline, `Esc` to close modals/drawers).

---

## How the RAG Pipeline Works

```text
PHASE 1 — INDEXING (when you upload a file or paste a note)
  Document (.pdf / .md / .txt)
    ──▶ Chunker (650 chars, 110-char overlap, page numbers preserved)
    ──▶ Ollama (nomic-embed-text, "search_document:" prefix)
    ──▶ ChromaDB (stored on disk in ./chroma_db with cosine metric)

PHASE 2 — QUERYING (every time you ask a question)
  Your Question (never stored in the DB)
    ──▶ Ollama (nomic-embed-text, "search_query:" prefix)
    ──▶ ChromaDB Cosine Similarity Search (returns Top-K matching chunks)
    ──▶ Grounded Prompt (system rules + Top-K chunks + your question)
    ──▶ Ollama (qwen2.5-coder:7b) ──▶ Streamed Answer with [1], [2] Citations
```

---

## Project Structure

```text
├── backend/
│   ├── config.py          # Settings & environment variable overrides
│   ├── chunker.py         # PDF/MD/TXT text extraction & overlapping chunker
│   ├── ollama_client.py   # Async Ollama client (embeddings, streaming chat, health)
│   ├── vector_store.py    # Persistent ChromaDB cosine-similarity store
│   ├── rag_service.py     # RAG orchestration (ingest, retrieve, SSE streaming)
│   └── main.py            # FastAPI routes & static frontend serving
├── frontend/
│   ├── index.html         # Semantic three-zone workbench markup
│   ├── styles.css         # Custom Swiss Archival Blueprint stylesheet
│   └── app.js             # Vanilla JS client (SSE streaming, uploads, inspector)
├── sample_docs/
│   ├── meridian_handbook.md         # Sample company handbook (Markdown)
│   ├── atlas_api_guide.txt          # Sample developer API reference (Plain text)
│   └── local_rag_architecture.pdf   # Sample 2-page PDF architecture guide
├── tests/
│   ├── test_chunker.py                   # Chunker & PDF page extraction tests
│   ├── test_vector_store.py              # ChromaDB cosine ranking & persistence tests
│   ├── test_api.py                       # FastAPI REST & SSE streaming tests
│   └── test_live_ollama_integration.py   # End-to-end test against live local Ollama
├── main.py                # Server launcher (`uv run python main.py`)
└── pyproject.toml         # uv / Python 3.12 project dependencies
```

---

## Prerequisites

1. **[Ollama](https://ollama.com)** installed and running locally on `http://127.0.0.1:11434`.
2. **[uv](https://docs.astral.sh/uv/)** (automatically provisions Python 3.12 and dependencies).
3. Pull the chat and embedding models in Ollama:
   ```bash
   ollama pull qwen2.5-coder:7b
   ollama pull nomic-embed-text
   ```

---

## Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Jaiadhithya/Rag_project.git
   cd Rag_project
   ```

2. **Install dependencies:**
   ```bash
   uv sync
   ```

3. **Start the server:**
   ```bash
   uv run python main.py
   ```

4. **Open in your browser:**
   Visit **http://127.0.0.1:8000**

On first startup, the 3 files in `sample_docs/` are automatically embedded into `chroma_db/` so you can start testing immediately with the starter prompts—or drag and drop your own `.pdf`, `.md`, and `.txt` files into the Knowledge Vault.

---

## Sample Documents Included

| File | Format | Example Question to Try |
| --- | --- | --- |
| `sample_docs/meridian_handbook.md` | Markdown | *"What is Meridian Labs' PTO rollover limit and sabbatical policy?"* |
| `sample_docs/atlas_api_guide.txt` | Plain Text | *"What are the Atlas API rate limits and webhook retry schedule?"* |
| `sample_docs/local_rag_architecture.pdf` | 2-page PDF | *"How does this local RAG pipeline compute similarity and protect privacy?"* |

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Ollama connectivity, installed models, and vector DB counts |
| `GET` | `/api/documents` | List all indexed documents with chunk & character counts |
| `GET` | `/api/documents/{doc_id}/chunks` | Inspect all stored ChromaDB chunks for a document |
| `POST` | `/api/documents/upload` | Upload & embed one or more `.pdf`, `.md`, or `.txt` files |
| `POST` | `/api/documents/note` | Embed & store a titled Markdown/text note directly |
| `POST` | `/api/documents/load-samples` | Re-index all files from `sample_docs/` |
| `DELETE` | `/api/documents/{doc_id}` | Remove a single document and its vectors |
| `DELETE` | `/api/documents` | Clear all vectors from ChromaDB |
| `POST` | `/api/chat` | Stream RAG response over SSE (`retrieval`, `token`, `done`) |

---

## Configuration (Optional Environment Variables)

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama API base URL |
| `OLLAMA_CHAT_MODEL` | `qwen2.5-coder:7b` | Default local Ollama chat model |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Local Ollama embedding model |
| `CHROMA_DIR` | `./chroma_db` | Persistent ChromaDB storage directory |
| `CHUNK_SIZE` | `650` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `110` | Character overlap between adjacent chunks |
| `DEFAULT_TOP_K` | `4` | Default number of chunks retrieved per query |
| `MAX_UPLOAD_BYTES` | `15728640` (15 MB) | Max upload size per file |

Example (PowerShell):
```powershell
$env:OLLAMA_CHAT_MODEL = "llama3.2"
uv run python main.py
```

---

## Running Tests

Run the full test suite (unit tests, ChromaDB cosine & persistence tests, FastAPI REST/SSE tests, and a live end-to-end integration test against your local Ollama instance):

```bash
uv run pytest -v
```

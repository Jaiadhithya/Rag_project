"""FastAPI application exposing the RAG API and serving the custom web frontend."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import Settings, settings as default_settings
from backend.ollama_client import OllamaError
from backend.rag_service import RAGService

logger = logging.getLogger("folio.rag")


class NoteRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=10, max_length=200_000)


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=4, ge=1, le=12)
    model: str | None = None
    doc_ids: list[str] | None = None
    history: list[ChatTurn] = Field(default_factory=list)


def _sse_frame(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    rag_service: RAGService | None = None,
    cfg: Settings = default_settings,
    auto_seed: bool = True,
) -> FastAPI:
    service = rag_service or RAGService(cfg=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if auto_seed and service.vector_store.stats()["chunk_count"] == 0:
            try:
                loaded = await service.load_sample_documents()
                if loaded:
                    logger.info("Auto-seeded %d sample documents into ChromaDB.", len(loaded))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipped auto-seeding sample documents: %s", exc)
        yield

    app = FastAPI(
        title="Folio — Local RAG Workbench",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.rag = service

    @app.get("/api/health")
    async def get_health() -> dict[str, Any]:
        return await service.health()

    @app.get("/api/documents")
    async def list_documents() -> dict[str, Any]:
        docs = service.vector_store.list_documents()
        stats = service.vector_store.stats()
        return {
            "documents": [asdict(d) for d in docs],
            **stats,
        }

    @app.get("/api/documents/{doc_id}/chunks")
    async def get_document_chunks(doc_id: str) -> dict[str, Any]:
        chunks = service.vector_store.get_document_chunks(doc_id)
        if not chunks:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"doc_id": doc_id, "chunks": chunks}

    @app.post("/api/documents/upload")
    async def upload_documents(files: list[UploadFile] = File(...)) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="No files provided.")

        results: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        for upload in files:
            filename = Path(upload.filename or "untitled.txt").name
            try:
                raw_bytes = await upload.read()
                if len(raw_bytes) > cfg.max_upload_bytes:
                    raise ValueError(
                        f"File '{filename}' exceeds max size of {cfg.max_upload_bytes // (1024 * 1024)} MB."
                    )
                res = await service.ingest_bytes(filename=filename, raw_bytes=raw_bytes)
                results.append(res)
            except ValueError as exc:
                errors.append({"filename": filename, "error": str(exc)})
            except OllamaError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc

        if not results and errors:
            raise HTTPException(status_code=400, detail=errors[0]["error"])

        return {
            "ingested": results,
            "errors": errors,
            **service.vector_store.stats(),
        }

    @app.post("/api/documents/note")
    async def add_note(payload: NoteRequest) -> dict[str, Any]:
        try:
            res = await service.ingest_note(title=payload.title, content=payload.content)
            return {**res, **service.vector_store.stats()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OllamaError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/documents/load-samples")
    async def load_samples() -> dict[str, Any]:
        try:
            loaded = await service.load_sample_documents()
            return {
                "ingested": loaded,
                **service.vector_store.stats(),
            }
        except OllamaError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str) -> dict[str, Any]:
        deleted = service.vector_store.delete_document(doc_id)
        if deleted == 0:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {
            "deleted_chunks": deleted,
            **service.vector_store.stats(),
        }

    @app.delete("/api/documents")
    async def clear_documents() -> dict[str, Any]:
        deleted = service.vector_store.clear_all()
        return {
            "deleted_chunks": deleted,
            **service.vector_store.stats(),
        }

    @app.post("/api/chat")
    async def chat_stream(payload: ChatRequest) -> StreamingResponse:
        async def event_generator():
            try:
                history_dicts = [t.model_dump() for t in payload.history]
                async for event_name, data in service.stream_answer(
                    question=payload.question,
                    top_k=payload.top_k,
                    model=payload.model,
                    history=history_dicts,
                    doc_ids=payload.doc_ids,
                ):
                    yield _sse_frame(event_name, data)
            except OllamaError as exc:
                yield _sse_frame("error", {"message": str(exc)})
            except Exception as exc:  # noqa: BLE001
                logger.exception("Unexpected error during RAG chat stream")
                yield _sse_frame("error", {"message": f"Pipeline error: {exc}"})

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    frontend_dir = cfg.frontend_dir
    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @app.get("/")
        async def serve_index() -> FileResponse:
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app()

"""Async HTTP client for local Ollama (embeddings, streaming chat, model health)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable or returns an error."""


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def list_models(self) -> list[dict[str, Any]]:
        """Fetch locally available models from Ollama."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                return data.get("models", [])
        except httpx.HTTPError as exc:
            raise OllamaError(f"Could not connect to Ollama at {self.base_url}: {exc}") from exc

    async def embed_texts(self, texts: list[str], model: str, *, is_query: bool = False) -> list[list[float]]:
        """Generate vector embeddings for one or more texts using Ollama /api/embed."""
        if not texts:
            return []

        prepared = self._prepare_embed_inputs(texts, model, is_query=is_query)

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": model, "input": prepared},
                )
                if resp.status_code == 404:
                    # Fallback for older Ollama versions using /api/embeddings
                    return await self._embed_legacy(client, prepared, model)
                resp.raise_for_status()
                data = resp.json()
                embeddings = data.get("embeddings")
                if not embeddings or len(embeddings) != len(texts):
                    raise OllamaError("Ollama returned an unexpected embedding response.")
                return embeddings
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()
            raise OllamaError(f"Ollama embedding error ({exc.response.status_code}): {detail}") from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Failed to reach Ollama for embeddings: {exc}") from exc

    async def _embed_legacy(
        self, client: httpx.AsyncClient, texts: list[str], model: str
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            resp = await client.post(
                f"{self.base_url}/api/embeddings",
                json={"model": model, "prompt": text},
            )
            resp.raise_for_status()
            vec = resp.json().get("embedding")
            if not vec:
                raise OllamaError("Ollama legacy embedding endpoint returned empty vector.")
            vectors.append(vec)
        return vectors

    @staticmethod
    def _prepare_embed_inputs(texts: list[str], model: str, *, is_query: bool) -> list[str]:
        """Apply official task prefixes when using nomic-embed models."""
        if "nomic-embed" in model.lower():
            prefix = "search_query: " if is_query else "search_document: "
            return [f"{prefix}{t}" for t in texts]
        return texts

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.2,
    ) -> AsyncIterator[str]:
        """Stream assistant tokens from Ollama /api/chat."""
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature},
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                    if resp.status_code >= 400:
                        body = await resp.aread()
                        raise OllamaError(
                            f"Ollama chat error ({resp.status_code}): {body.decode('utf-8', errors='replace')}"
                        )
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        if "error" in chunk:
                            raise OllamaError(f"Ollama stream error: {chunk['error']}")
                        content = chunk.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if chunk.get("done"):
                            break
        except httpx.HTTPError as exc:
            raise OllamaError(f"Failed to stream chat from Ollama: {exc}") from exc

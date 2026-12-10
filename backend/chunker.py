"""Document parsing (.pdf, .md, .txt) and paragraph-aware overlapping chunker."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


@dataclass(frozen=True)
class TextChunk:
    text: str
    chunk_index: int
    source: str
    page: int | None = None


def extract_text_pages(filename: str, raw_bytes: bytes) -> list[tuple[int | None, str]]:
    """Extract (page_number_or_None, text) pairs from supported document formats."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file format '{ext or 'unknown'}'. Supported formats: {supported}")

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[tuple[int | None, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, _normalize_whitespace(text)))
        if not pages:
            raise ValueError(f"No extractable text found in PDF '{filename}'.")
        return pages

    # .txt or .md
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1", errors="replace")

    cleaned = _normalize_whitespace(decoded)
    if not cleaned:
        raise ValueError(f"File '{filename}' contains no readable text.")
    return [(None, cleaned)]


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_long_segment(segment: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split an oversized block along sentence or word boundaries with overlap."""
    if len(segment) <= chunk_size:
        return [segment]

    # Try sentence boundaries first
    sentences = re.split(r"(?<=[.!?])\s+", segment)
    pieces: list[str] = []
    current = ""

    for sentence in sentences:
        if not sentence:
            continue
        if len(sentence) > chunk_size:
            # Hard-split very long sentence by words
            if current:
                pieces.append(current.strip())
                current = ""
            words = sentence.split(" ")
            buf = ""
            for word in words:
                candidate = f"{buf} {word}".strip() if buf else word
                if len(candidate) <= chunk_size:
                    buf = candidate
                else:
                    if buf:
                        pieces.append(buf)
                    # If single word exceeds chunk_size, slice directly
                    if len(word) > chunk_size:
                        step = max(1, chunk_size - chunk_overlap)
                        for start in range(0, len(word), step):
                            pieces.append(word[start : start + chunk_size])
                        buf = ""
                    else:
                        tail = buf[-chunk_overlap:].strip() if (buf and chunk_overlap > 0) else ""
                        buf = f"{tail} {word}".strip() if tail and len(tail) + len(word) + 1 <= chunk_size else word
            if buf:
                current = buf
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                pieces.append(current.strip())
            if chunk_overlap > 0 and current:
                overlap_text = _tail_words(current, chunk_overlap)
                candidate_with_overlap = f"{overlap_text} {sentence}".strip()
                current = candidate_with_overlap if len(candidate_with_overlap) <= chunk_size else sentence
            else:
                current = sentence

    if current.strip():
        pieces.append(current.strip())

    return pieces


def _tail_words(text: str, max_chars: int) -> str:
    """Return roughly the last max_chars of text without cutting a word in half."""
    if len(text) <= max_chars:
        return text
    sliced = text[-max_chars:]
    space_idx = sliced.find(" ")
    if 0 < space_idx < len(sliced) - 1:
        return sliced[space_idx + 1 :].strip()
    return sliced.strip()


def chunk_document(
    filename: str,
    raw_bytes: bytes,
    chunk_size: int = 650,
    chunk_overlap: int = 110,
) -> list[TextChunk]:
    """Extract and split a document into overlapping semantic chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    pages = extract_text_pages(filename, raw_bytes)
    chunks: list[TextChunk] = []
    chunk_index = 0

    for page_num, page_text in pages:
        paragraphs = [p.strip() for p in re.split(r"\n\n+", page_text) if p.strip()]
        buffer = ""

        for para in paragraphs:
            if len(para) > chunk_size:
                if buffer:
                    chunks.append(TextChunk(text=buffer, chunk_index=chunk_index, source=filename, page=page_num))
                    chunk_index += 1
                    buffer = ""
                for sub in _split_long_segment(para, chunk_size, chunk_overlap):
                    chunks.append(TextChunk(text=sub, chunk_index=chunk_index, source=filename, page=page_num))
                    chunk_index += 1
                continue

            candidate = f"{buffer}\n\n{para}" if buffer else para
            if len(candidate) <= chunk_size:
                buffer = candidate
            else:
                chunks.append(TextChunk(text=buffer, chunk_index=chunk_index, source=filename, page=page_num))
                chunk_index += 1
                if chunk_overlap > 0:
                    overlap_tail = _tail_words(buffer, chunk_overlap)
                    combined = f"{overlap_tail}\n\n{para}"
                    buffer = combined if len(combined) <= chunk_size else para
                else:
                    buffer = para

        if buffer:
            chunks.append(TextChunk(text=buffer, chunk_index=chunk_index, source=filename, page=page_num))
            chunk_index += 1

    return chunks

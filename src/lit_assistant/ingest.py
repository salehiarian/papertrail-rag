"""PDF ingestion utilities.

Provide simple functions to load PDF files from a directory and extract
their text into lightweight `Document` objects.

Requires: pypdf (pip install pypdf)
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from bisect import bisect_right

from .config import CHUNK_SIZE, CHUNK_OVERLAP, DEFAULT_PAPERS_DIR

try:
    import pypdf
except Exception:  # pragma: no cover - import-time hint
    pypdf = None

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Lightweight document container for ingested files."""

    id: str
    path: str
    metadata: Dict[str, object] = field(default_factory=dict)
    text: str = ""


def load_pdfs_from_dir(directory: str) -> List[Document]:
    """Discover PDF files under `directory` and return Document objects.

    The function recursively finds files with the `.pdf` extension.
    It does not perform text extraction — use `parse_documents` or
    `load_and_parse_pdfs` to fill `Document.text`.
    """
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    docs: List[Document] = []
    for p in sorted(root.rglob("*.pdf")):
        docs.append(Document(id=_make_doc_id(root, p), path=str(p), metadata={"size": p.stat().st_size}))
    return docs


def _make_doc_id(root: Path, p: Path) -> str:
    """Generate a stable document id using a path relative to `root` when possible.

    This avoids collisions when two files share the same filename in
    different subdirectories.
    """
    try:
        return str(p.relative_to(root))
    except Exception:
        return str(p)


def _extract_text_from_pdf(path: str) -> Tuple[str, List[str]]:
    """Extract page-level text from `path` and return (full_text, page_texts).

    This helper delegates the low-level PDF reading to `_extract_page_texts`
    and composes the full text using `\n\n` separators.
    """
    page_texts = _extract_page_texts(path)
    full_text = _join_pages(page_texts)
    return full_text, page_texts


def _extract_page_texts(path: str) -> List[str]:
    """Return a list of raw page strings (one entry per PDF page).

    Returns empty strings for pages where extraction failed to preserve
    page indexing.
    """
    if pypdf is None:
        raise RuntimeError("pypdf is required for PDF text extraction. Install with `pip install pypdf`.")

    page_texts: List[str] = []
    with open(path, "rb") as fh:
        reader = pypdf.PdfReader(fh)
        for page in reader.pages:
            try:
                page_texts.append(page.extract_text() or "")
            except Exception:
                page_texts.append("")
    return page_texts


def _join_pages(page_texts: List[str]) -> str:
    """Join `page_texts` into a single string using two newlines between pages.

    Filters out empty pages so the result isn't bloated with separators.
    """
    return "\n\n".join([p for p in page_texts if p])


def parse_documents(docs: List[Document]) -> List[Document]:
    """Populate `Document.text` for each Document in `docs`.

    Returns the same list for convenience.
    """
    for doc in docs:
        try:
            text, page_texts = _extract_text_from_pdf(doc.path)
            doc.text = text
            doc.metadata.setdefault("parsed", True)
            doc.metadata.setdefault("pages", len(page_texts))
            doc.metadata.setdefault("page_texts", page_texts)
        except Exception as e:
            logger.exception("Failed to extract text from %s: %s", doc.path, e)
            doc.metadata.setdefault("parsed", False)
            doc.metadata.setdefault("error", str(e))
    return docs


def load_and_parse_pdfs(directory: str) -> List[Document]:
    """Convenience helper: discover PDFs and extract their text.

    Example:
        docs = load_and_parse_pdfs(DEFAULT_PAPERS_DIR)
    """
    docs = load_pdfs_from_dir(directory)
    return parse_documents(docs)


def split_text_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split `text` into chunks of up to `chunk_size` characters with `chunk_overlap`.

    This is a simple character-based splitter that preserves overlap between
    consecutive chunks. It is fast and predictable; for more advanced
    splitting (sentence-aware, token-based) swap this implementation.
    """
    if not text:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")

    chunks: List[str] = []
    text_len = len(text)
    start = 0
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end]
        chunks.append(chunk)
        if end >= text_len:
            break
        start = max(0, end - chunk_overlap)

    return chunks


def split_document(doc: Document, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[Document]:
    """Split a single `Document` into multiple chunk-Documents.

    Each returned Document has `metadata['original_id']` and `metadata['chunk_index']`.
    """
    text = doc.text or ""
    if not text:
        return []

    page_texts = doc.metadata.get("page_texts")
    page_offsets: Optional[List[int]] = None
    if page_texts:
        page_offsets = []
        offset = 0
        for i, ptext in enumerate(page_texts):
            offset += len(ptext)
            page_offsets.append(offset)
            if i != len(page_texts) - 1:
                offset += 2

    out: List[Document] = []
    text_len = len(text)
    start = 0
    idx = 0
    while start < text_len:
        end = min(start + chunk_size, text_len)
        part = text[start:end]

        meta = dict(doc.metadata)
        meta.update({"original_id": doc.id, "chunk_index": idx, "chunk_length": len(part)})

        if page_offsets:
            page_start = bisect_right(page_offsets, start)
            page_end = bisect_right(page_offsets, end - 1)
            page_start = max(0, min(page_start, len(page_offsets) - 1))
            page_end = max(0, min(page_end, len(page_offsets) - 1))
            meta.update({"page_start": page_start, "page_end": page_end})

        meta.pop("page_texts", None)

        chunk_id = f"{doc.id}__chunk{idx}"
        out.append(Document(id=chunk_id, path=doc.path, metadata=meta, text=part))

        if end >= text_len:
            break
        start = max(0, end - chunk_overlap)
        idx += 1

    return out


def split_documents(docs: List[Document], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[Document]:
    """Split a list of Documents into many smaller Documents (chunks).

    Returns a flattened list of chunked Documents suitable for embedding and
    indexing in a vector store.
    """
    out: List[Document] = []
    for d in docs:
        out.extend(split_document(d, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return out
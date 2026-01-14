import os
from pathlib import Path

import pytest

from lit_assistant import ingest


def create_file(path: Path, size: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = ("x" * size) if size > 0 else "dummy"
    path.write_text(content)


def test_load_pdfs_from_dir_uses_relative_ids_and_size(tmp_path: Path):
    base = tmp_path / "papers"
    # two files with same filename in different subfolders
    f1 = base / "a" / "paper.pdf"
    f2 = base / "b" / "paper.pdf"
    create_file(f1, size=10)
    create_file(f2, size=20)

    docs = ingest.load_pdfs_from_dir(str(base))
    ids = {d.id for d in docs}
    assert len(docs) == 2
    # ids should be relative paths (no collisions)
    assert "a/paper.pdf" in ids or "a\\paper.pdf" in ids
    assert "b/paper.pdf" in ids or "b\\paper.pdf" in ids
    # sizes present in metadata
    sizes = {d.metadata.get("size") for d in docs}
    assert 10 in sizes and 20 in sizes


def test_split_text_into_chunks_basic():
    text = "a" * 2500
    chunks = ingest.split_text_into_chunks(text, chunk_size=1000, chunk_overlap=200)
    lengths = [len(c) for c in chunks]
    assert lengths == [1000, 1000, 900]
    # overlapping: second chunk should start at 800
    assert chunks[0][-200:] == chunks[1][:200]


def test_split_text_into_chunks_edge_cases():
    assert ingest.split_text_into_chunks("", 1000) == []
    with pytest.raises(ValueError):
        ingest.split_text_into_chunks("x", chunk_size=0)
    with pytest.raises(ValueError):
        ingest.split_text_into_chunks("x", chunk_size=10, chunk_overlap=-1)


def test_parse_documents_with_fake_pypdf(monkeypatch, tmp_path: Path):
    # create a fake pdf file (content not used by fake reader)
    p = tmp_path / "doc.pdf"
    create_file(p, size=5)

    class FakePage:
        def __init__(self, text):
            self._text = text

        def extract_text(self):
            return self._text

    class FakeReader:
        def __init__(self, fh):
            # two pages, second empty
            self.pages = [FakePage("Page One"), FakePage("")]

    fake = type("fake_mod", (), {"PdfReader": FakeReader})
    monkeypatch.setattr(ingest, "pypdf", fake)

    doc = ingest.Document(id="d1", path=str(p))
    docs = ingest.parse_documents([doc])
    assert docs[0].metadata.get("parsed") is True
    assert docs[0].metadata.get("pages") == 2
    assert docs[0].metadata.get("page_texts") == ["Page One", ""]
    # full text should join only non-empty pages
    assert docs[0].text == "Page One"


def test_parse_documents_handles_extraction_error(monkeypatch, tmp_path: Path):
    p = tmp_path / "bad.pdf"
    create_file(p)

    def bad_reader(fh):
        raise RuntimeError("broken")

    fake = type("fake_mod", (), {"PdfReader": bad_reader})
    monkeypatch.setattr(ingest, "pypdf", fake)

    doc = ingest.Document(id="bad", path=str(p))
    docs = ingest.parse_documents([doc])
    assert docs[0].metadata.get("parsed") is False
    assert "error" in docs[0].metadata


def test_split_document_page_ranges():
    # three pages with known lengths
    pages = ["A" * 50, "B" * 50, "C" * 50]
    full = "\n\n".join(pages)
    doc = ingest.Document(id="paper.pdf", path="/tmp/paper.pdf", text=full, metadata={"page_texts": pages})

    chunks = ingest.split_document(doc, chunk_size=60, chunk_overlap=0)
    # first chunk spans page 0..1
    assert chunks[0].metadata["page_start"] == 0
    assert chunks[0].metadata["page_end"] == 1
    # last chunk ends on last page
    assert chunks[-1].metadata["page_end"] == 2

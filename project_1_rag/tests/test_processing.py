import pytest

from project_1_rag.app.core.errors import DocumentLoadError
from project_1_rag.app.ingestion.chunker import build_splitter, split_pages
from project_1_rag.app.ingestion.loader import Page, clean_text, decode_text, load_document
from project_1_rag.tests.helpers import make_pdf


def test_clean_text_normalizes_whitespace_and_hyphenation():
    raw = "Hel-\nlo   world\u200b\r\n\r\n\r\n\r\nNext\x00 line"
    assert clean_text(raw) == "Hello world\n\nNext line"


def test_clean_text_normalizes_arabic_presentation_forms():
    assert clean_text("\ufe8d\ufedf") == "\u0627\u0644"


def test_decode_text_handles_utf8_bom_and_cp1256():
    assert decode_text("مرحبا".encode("utf-8-sig")) == "مرحبا"
    assert decode_text("مرحبا".encode("cp1256")) == "مرحبا"


def test_txt_loader_returns_single_page_without_number(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("Some useful content here.", encoding="utf-8")
    pages = load_document(path, "txt")
    assert pages == [Page(number=None, text="Some useful content here.")]


def test_pdf_loader_preserves_page_numbers(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(make_pdf(["First page about leave policy", "Second page about probation"]))
    pages = load_document(path, "pdf")
    assert [p.number for p in pages] == [1, 2]
    assert "leave policy" in pages[0].text and "probation" in pages[1].text


def test_corrupted_pdf_raises_load_error(tmp_path):
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"%PDF-1.4\nthis is not really a pdf structure at all")
    with pytest.raises(DocumentLoadError):
        load_document(path, "pdf")


def test_pdf_without_text_raises_load_error(tmp_path):
    path = tmp_path / "blank.pdf"
    path.write_bytes(make_pdf([""]))
    with pytest.raises(DocumentLoadError):
        load_document(path, "pdf")


def test_chunks_keep_metadata_and_respect_size():
    text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(80))
    chunks = split_pages([Page(3, text)], "doc1", "file.pdf", 300, 50)
    assert len(chunks) > 3
    assert all(c.page == 3 and c.filename == "file.pdf" and c.doc_id == "doc1" for c in chunks)
    assert all(len(c.text) <= 300 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunk_overlap_is_applied():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = split_pages([Page(None, text)], "d", "f.txt", 200, 60)
    first_tail = set(chunks[0].text.split()[-4:])
    assert first_tail & set(chunks[1].text.split())


def test_duplicate_chunks_are_removed():
    block = "Repeated paragraph with enough words to matter."
    chunks = split_pages([Page(1, block + "\n\n" + block)], "d", "f.txt", 60, 0)
    assert len({c.text for c in chunks}) == len(chunks)


def test_invalid_splitter_configuration_fails_fast():
    with pytest.raises(ValueError):
        build_splitter(100, 100)
    with pytest.raises(ValueError):
        build_splitter(0, 0)

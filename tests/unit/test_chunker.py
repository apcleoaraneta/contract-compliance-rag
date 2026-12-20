import pytest
from app.documents.schemas import Document, Chunk
from app.documents.chunker import chunk_document

def test_chunking_small_document():
    doc = Document(filename="small.pdf", pages={1: "This is a small document."})
    chunks = chunk_document(doc, chunk_size=50, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].text == "This is a small document."
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].document_id == doc.document_id

def test_chunking_multipage_document():
    doc = Document(filename="multi.pdf", pages={
        1: "Page 1 content.",
        2: "Page 2 content.",
        3: "Page 3 content."
    })
    chunks = chunk_document(doc, chunk_size=50, overlap=10)
    assert len(chunks) == 3
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert chunks[2].page_number == 3
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_index == i
        assert chunk.metadata["filename"] == "multi.pdf"

def test_chunking_very_short_page():
    doc = Document(filename="short.pdf", pages={1: "Short"})
    chunks = chunk_document(doc, chunk_size=500, overlap=100)
    assert len(chunks) == 1
    assert chunks[0].text == "Short"

def test_chunking_empty_page():
    doc = Document(filename="empty.pdf", pages={1: "", 2: "  \n  ", 3: "Content"})
    chunks = chunk_document(doc, chunk_size=50, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].text == "Content"
    assert chunks[0].page_number == 3

def test_chunking_long_page_and_overlap():
    text = "A" * 100
    doc = Document(filename="long.pdf", pages={1: text})
    # Size 40, overlap 10.
    # 0-40, 30-70, 60-100 -> 3 chunks
    chunks = chunk_document(doc, chunk_size=40, overlap=10)
    assert len(chunks) == 3
    assert chunks[0].text == "A" * 40
    assert chunks[1].text == "A" * 40
    assert chunks[2].text == "A" * 40

def test_ordering():
    doc = Document(filename="order.pdf", pages={1: "First page", 2: "Second page"})
    chunks = chunk_document(doc, chunk_size=5, overlap=0)
    assert len(chunks) == 5
    indices = [c.chunk_index for c in chunks]
    assert indices == [0, 1, 2, 3, 4]

def test_metadata_preserved():
    doc = Document(filename="meta.pdf", pages={1: "Some text"})
    chunks = chunk_document(doc, chunk_size=50, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].metadata["filename"] == "meta.pdf"


def test_normalizes_nbsp_and_blank_lines():
    doc = Document(filename="nbsp.pdf", pages={1: "Clause\xa01\r\n   \r\nClause\xa0\xa02"})
    chunks = chunk_document(doc, chunk_size=200, overlap=20)
    assert len(chunks) == 1
    assert "\xa0" not in chunks[0].text
    assert chunks[0].text == "Clause 1\n\nClause 2"


def test_splits_at_sentence_or_word_boundary():
    text = (
        "Either party may terminate this Agreement with thirty days prior written notice. "
        "Total liability under this Agreement shall not exceed fees paid in the prior year."
    )
    doc = Document(filename="clause.pdf", pages={1: text})
    chunks = chunk_document(doc, chunk_size=90, overlap=10)
    assert len(chunks) >= 2
    assert chunks[0].text.endswith(".")


def test_invalid_chunk_params_raise():
    doc = Document(filename="bad.pdf", pages={1: "Some text"})
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=50, overlap=-1)
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=50, overlap=50)


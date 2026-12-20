import os

import pymupdf
import pytest

from app.documents import pdf_loader
from app.documents.pdf_loader import load_pdf
from app.documents.schemas import Document


def test_load_valid_pdf():
    pdf_path = "data/samples/creditcards_affiliate_agreement.pdf"
    if not os.path.exists(pdf_path):
        pytest.skip("Sample PDF not found for testing")

    doc = load_pdf(pdf_path)

    assert isinstance(doc, Document)
    assert doc.filename == os.path.basename(pdf_path)
    assert len(doc.pages) > 0
    assert isinstance(doc.pages[1], str)


def test_load_missing_pdf():
    with pytest.raises(FileNotFoundError):
        load_pdf("data/raw/does_not_exist.pdf")


def test_load_rejects_empty_text_pdf(tmp_path):
    blank_pdf = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(blank_pdf))
    doc.close()

    with pytest.raises(ValueError, match="No extractable text found in PDF"):
        load_pdf(str(blank_pdf))


def test_load_rejects_corrupt_pdf(tmp_path):
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nnot valid pdf structure")

    with pytest.raises(ValueError):
        load_pdf(str(corrupt_pdf))


def test_load_enforces_page_and_char_limits(tmp_path, monkeypatch):
    pdf_path = tmp_path / "multi.pdf"
    doc = pymupdf.open()
    for i in range(4):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1} contract clause text for testing limits.")
    doc.save(str(pdf_path))
    doc.close()

    monkeypatch.setattr(pdf_loader, "MAX_PDF_PAGES", 2)
    with pytest.raises(ValueError, match="maximum allowed page count"):
        load_pdf(str(pdf_path))

    monkeypatch.setattr(pdf_loader, "MAX_PDF_PAGES", 100)
    monkeypatch.setattr(pdf_loader, "MAX_EXTRACTED_CHARS", 20)
    with pytest.raises(ValueError, match="maximum extracted text limit"):
        load_pdf(str(pdf_path))


def test_load_synthetic_sample_pdfs():
    for sample in (
        "data/samples/sample_compliant_saas.pdf",
        "data/samples/sample_high_risk_saas.pdf",
    ):
        doc = load_pdf(sample)
        assert len(doc.pages) == 2
        assert sum(len(t) for t in doc.pages.values()) > 500

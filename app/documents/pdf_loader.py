import os
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.documents.schemas import Document

MAX_PDF_PAGES = 100
MAX_EXTRACTED_CHARS = 500_000


def load_pdf(filepath: str) -> Document:
    """Reads a PDF using pypdf and returns a structured Document object."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Could not find file at {filepath}")

    filename = os.path.basename(filepath)
    extracted_pages: dict[int, str] = {}

    try:
        reader = PdfReader(filepath)
    except (PdfReadError, ValueError, OSError) as exc:
        raise ValueError("Corrupt or unreadable PDF file") from exc

    if len(reader.pages) > MAX_PDF_PAGES:
        raise ValueError(f"PDF exceeds maximum allowed page count of {MAX_PDF_PAGES}")

    total_chars = 0
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            raise ValueError("Failed to extract text from PDF") from exc

        text = text.strip()
        total_chars += len(text)
        if total_chars > MAX_EXTRACTED_CHARS:
            raise ValueError(
                f"PDF exceeds maximum extracted text limit of {MAX_EXTRACTED_CHARS} characters"
            )
        extracted_pages[page_num] = text

    if total_chars == 0:
        raise ValueError("No extractable text found in PDF")

    return Document(filename=filename, pages=extracted_pages)

import logging
import os
import secrets
import threading
import time
from collections import deque
from typing import Optional

from fastapi import APIRouter, Depends, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app import config
from app.documents.annotator import generate_annotated_pdf
from app.documents.pdf_loader import load_pdf
from app.rag.indexer import index_document
from app.review.pipeline import resolve_canonical_category, run_all_reviews, run_single_review
from app.storage.database import get_db
from app.storage.models import DBDocument, DBReview, DBReviewFinding

logger = logging.getLogger(__name__)

RAW_DATA_DIR = os.path.abspath(os.path.join("data", "raw"))
SAMPLES_DATA_DIR = os.path.abspath(os.path.join("data", "samples"))

_RATE_WINDOW_SECONDS = 60.0
_rate_lock = threading.Lock()
_rate_buckets: dict[str, deque[float]] = {}


def reset_rate_limiter() -> None:
    with _rate_lock:
        _rate_buckets.clear()


def enforce_rate_limit(request: Request) -> None:
    limit = config.RATE_LIMIT_PER_MINUTE
    if limit <= 0:
        return

    client_ip = request.client.host if request.client and request.client.host else "unknown"
    now = time.monotonic()
    cutoff = now - _RATE_WINDOW_SECONDS

    with _rate_lock:
        bucket = _rate_buckets.get(client_ip)
        if bucket is None:
            bucket = deque()
            _rate_buckets[client_ip] = bucket

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= limit:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please try again later.",
            )

        bucket.append(now)

        if len(_rate_buckets) > 1000:
            stale_ips = [ip for ip, b in _rate_buckets.items() if not b or b[-1] <= cutoff]
            for ip in stale_ips:
                del _rate_buckets[ip]


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")):
    if config.API_KEY:
        if not x_api_key or not secrets.compare_digest(
            x_api_key.encode("utf-8"),
            config.API_KEY.encode("utf-8"),
        ):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _resolve_safe_path(base_dir: str, filename: str) -> str:
    if (
        not filename
        or os.path.basename(filename) != filename
        or ".." in filename
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
    ):
        raise HTTPException(status_code=400, detail="Invalid filename")

    real_base = os.path.realpath(base_dir)
    real_target = os.path.realpath(os.path.join(real_base, filename))
    try:
        common = os.path.commonpath([real_base, real_target])
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid file path")

    if common != real_base or real_target == real_base:
        raise HTTPException(status_code=400, detail="Invalid file path")
    return real_target


def _resolve_raw_path(filename: str) -> str:
    return _resolve_safe_path(RAW_DATA_DIR, filename)


def _resolve_sample_path(filename: str) -> str:
    return _resolve_safe_path(SAMPLES_DATA_DIR, filename)


router = APIRouter(dependencies=[Depends(verify_api_key)])


class ReviewRequest(BaseModel):
    category: str


def _cleanup_failed_ingest(db: Session, doc_id: str, save_path: Optional[str]) -> None:
    if save_path and os.path.exists(save_path):
        try:
            os.remove(save_path)
        except OSError:
            logger.warning("Failed to remove orphan file %s", save_path)

    try:
        db.rollback()
        orphan = db.query(DBDocument).filter(DBDocument.id == doc_id).first()
        if orphan is not None:
            db.delete(orphan)
            db.commit()
    except Exception:
        logger.exception("Failed to clean up orphan DBDocument %s", doc_id)
        db.rollback()


def _ingest_pdf_bytes(safe_name: str, content: bytes, db: Session) -> dict:
    db_doc = DBDocument(filename=safe_name, status="UPLOADED")
    db.add(db_doc)
    db.commit()
    db.refresh(db_doc)

    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    save_path = _resolve_raw_path(f"{db_doc.id}.pdf")

    try:
        with open(save_path, "wb") as dst:
            dst.write(content)

        doc_model = load_pdf(save_path)
        doc_model.document_id = db_doc.id
        doc_model.filename = safe_name
        index_document(doc_model)

        db_doc.status = "INDEXED"
        db.commit()
    except ValueError as exc:
        _cleanup_failed_ingest(db, db_doc.id, save_path)
        raise HTTPException(status_code=422, detail=str(exc))
    except HTTPException:
        _cleanup_failed_ingest(db, db_doc.id, save_path)
        raise
    except Exception as exc:
        logger.exception("Internal error during ingestion for document %s", db_doc.id)
        _cleanup_failed_ingest(db, db_doc.id, save_path)
        err_str = str(exc)
        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
            raise HTTPException(
                status_code=429,
                detail="Gemini API rate limit reached. Please wait a minute and try again.",
            )
        raise HTTPException(status_code=500, detail="Internal server error during document ingestion.")

    return {"document_id": db_doc.id, "filename": safe_name, "status": "INDEXED"}


@router.get("/api/samples")
def list_sample_contracts():
    if not os.path.isdir(SAMPLES_DATA_DIR):
        return {"samples": []}
    real_base = os.path.realpath(SAMPLES_DATA_DIR)
    files = []
    for f in sorted(os.listdir(SAMPLES_DATA_DIR)):
        if not f.lower().endswith(".pdf"):
            continue
        real_path = os.path.realpath(os.path.join(real_base, f))
        try:
            in_base = os.path.commonpath([real_base, real_path]) == real_base
        except ValueError:
            in_base = False
        if in_base and os.path.isfile(real_path):
            files.append(f)
    files.sort(key=lambda name: (0 if name.startswith("sample_") else 1, name))
    return {"samples": files}


@router.post("/api/ingest-sample/{filename}", dependencies=[Depends(enforce_rate_limit)])
def ingest_sample_contract(filename: str, db: Session = Depends(get_db)):
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF sample files are supported.")
    sample_path = _resolve_sample_path(filename)
    if not os.path.isfile(sample_path):
        raise HTTPException(status_code=404, detail="Sample contract not found.")

    with open(sample_path, "rb") as src:
        content = src.read(config.MAX_UPLOAD_BYTES + 1)
    if len(content) > config.MAX_UPLOAD_BYTES or not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Sample file is invalid.")

    safe_name = os.path.basename(sample_path)
    return _ingest_pdf_bytes(safe_name, content, db)


@router.post("/api/ingest", dependencies=[Depends(enforce_rate_limit)])
def ingest_contract(file: UploadFile = File(...), db: Session = Depends(get_db)):
    safe_name = os.path.basename(file.filename or "").strip()
    if not safe_name or not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(content) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds maximum allowed size.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")

    return _ingest_pdf_bytes(safe_name, content, db)


@router.post("/api/review/{document_id}", dependencies=[Depends(enforce_rate_limit)])
def review_single_category(document_id: str, request: ReviewRequest, db: Session = Depends(get_db)):
    canonical_category = resolve_canonical_category(request.category)
    if canonical_category is None:
        raise HTTPException(status_code=400, detail="Unsupported review category.")

    db_doc = db.query(DBDocument).filter(DBDocument.id == document_id).first()
    if not db_doc or db_doc.status != "INDEXED":
        raise HTTPException(status_code=400, detail="Document must be INDEXED first")

    try:
        return run_single_review(db, document_id, canonical_category)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("Internal error during single-category review for document %s", document_id)
        raise HTTPException(status_code=500, detail="Internal server error during contract review.")


@router.post("/api/review-all/{document_id}", dependencies=[Depends(enforce_rate_limit)])
def review_all_categories(document_id: str, db: Session = Depends(get_db)):
    db_doc = db.query(DBDocument).filter(DBDocument.id == document_id).first()
    if not db_doc or db_doc.status != "INDEXED":
        raise HTTPException(status_code=400, detail="Document must be INDEXED first")
    try:
        return run_all_reviews(document_id)
    except Exception:
        logger.exception("Internal error during full review for document %s", document_id)
        raise HTTPException(status_code=500, detail="Internal server error during contract review.")


@router.post("/api/annotate/{document_id}")
def annotate_contract(document_id: str, db: Session = Depends(get_db)):
    db_doc = db.query(DBDocument).filter(DBDocument.id == document_id).first()
    if not db_doc:
        raise HTTPException(status_code=404, detail="Document not found")

    filepath = _resolve_raw_path(f"{db_doc.id}.pdf")
    if not os.path.isfile(filepath):
        raise HTTPException(status_code=404, detail="Original PDF file not found on server")

    output_filename = f"{db_doc.id}_REVIEWED.pdf"
    output_path = _resolve_raw_path(output_filename)

    latest_review = (
        db.query(DBReview)
        .filter(DBReview.document_id == document_id)
        .order_by(DBReview.created_at.desc())
        .first()
    )
    if latest_review is not None:
        db_findings = (
            db.query(DBReviewFinding)
            .filter(
                DBReviewFinding.review_id == latest_review.id,
                DBReviewFinding.requires_review.is_(True),
            )
            .all()
        )
    else:
        db_findings = (
            db.query(DBReviewFinding)
            .filter(
                DBReviewFinding.document_id == document_id,
                DBReviewFinding.requires_review.is_(True),
            )
            .all()
        )

    findings_to_use = []
    for df in db_findings:
        excerpt = df.contract_excerpt or (
            df.contract_value if df.contract_value and len(df.contract_value) > 10 else ""
        )
        findings_to_use.append({
            "category": df.category,
            "severity": df.severity,
            "issue": df.issue,
            "contract_value": df.contract_value,
            "contract_excerpt": excerpt,
            "page": int(df.page) if str(df.page).isdigit() else 1,
        })

    generate_annotated_pdf(filepath, findings_to_use, output_path)

    return {
        "status": "success",
        "annotated_filename": output_filename,
        "download_url": f"/api/download/{output_filename}",
    }


@router.get("/api/download/{filename}")
def download_annotated_contract(filename: str):
    filepath = _resolve_raw_path(filename)
    if (
        not filename.lower().endswith("_reviewed.pdf")
        or not filepath.lower().endswith("_reviewed.pdf")
        or not os.path.isfile(filepath)
    ):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(
        filepath,
        media_type="application/pdf",
        filename=os.path.basename(filepath),
        headers={"Cache-Control": "private, no-store"},
    )

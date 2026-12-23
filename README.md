# Contract Compliance RAG

Upload a B2B SaaS contract PDF, check it against 8 common legal risk rules, and download a highlighted PDF pinpointing each risky clause. Built with FastAPI, hybrid search (Qdrant + BM25 + RRF), Google Gemini, and deterministic Python policy rules.

![Contract Compliance RAG UI](docs/ui-preview.png)

## Architecture

```text
PDF Upload / Sample Contract (POST /api/ingest, POST /api/ingest-sample/{filename})
  -> Validation (PDF extension, size cap, %PDF- magic bytes, page/char limits, realpath containment)
  -> pypdf text extraction + whitespace normalization (\xa0 / messy line-break cleanup)
  -> Boundary-aware recursive chunking (1000 chars, 150 overlap)
  -> Batched Gemini embeddings (gemini-embedding-001, 768 dims, 429/503 retry backoff) -> Qdrant

Contract Review (POST /api/review-all/{document_id})
  -> 8 isolated policy categories run concurrently (ThreadPoolExecutor)
  -> Legal synonym query expansion per category
  -> Hybrid retrieval: Qdrant cosine search + paginated BM25Okapi fused via RRF (k=60)
  -> Google Gemini structured Pydantic output (system instruction isolation + model fallback)
  -> Deterministic Python Policy Engine overrides final severity and risk (fail-closed)
  -> Review and findings persisted via SQLAlchemy (Postgres or local SQLite WAL fallback)

PDF Highlighting (POST /api/annotate/{document_id} -> GET /api/download/{filename})
  -> PyMuPDF atomically highlights verbatim violating excerpts by severity color
```

## How It Works

- **Hybrid Retrieval + RRF:** Combines Gemini dense embeddings (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) with `BM25Okapi` keyword search fused via Reciprocal Rank Fusion so both paraphrased clauses and exact terms (`GDPR`, `CCPA`, `DPA`, `30 days`, `Delaware`) surface near the top.
- **Deterministic Policy Engine:** Gemini extracts clause values and verbatim quotes into Pydantic `Literal` schemas (`ReviewResult`) inside `<contract_evidence>` prompt boundaries, then plain Python rules in `app/review/rules.py` and `app/review/policy_engine.py` decide the final risk level so model drift or prompt injection inside a contract cannot weaken thresholds.
- **Built-in Web UI:** Single-page interface served at `/` with PDF drag-and-drop upload, bundled sample SaaS contracts, live review progress, and highlighted PDF downloads.
- **PDF Cleanup & Highlighting:** Normalizes `\xa0` non-breaking spaces and irregular line breaks before chunking, then uses PyMuPDF to highlight violating excerpts back onto a downloadable `_REVIEWED.pdf`.
- **Upload & API Guardrails:** Checks `%PDF-` magic bytes, page/character/chunk limits, and `os.path.realpath` path containment; stores uploads under opaque UUID filenames; applies per-IP rate limiting, optional `X-API-Key` auth, security headers, SQLite WAL mode, and a non-root Docker image.

## Testing & Evals

- **Unit, API & Concurrency Tests (`pytest -v`):** 52 offline tests covering chunking edge cases, PDF limits, hybrid RRF fusion, all 8 policy rules, prompt-injection boundaries, path traversal, rate limiting, orphan cleanup, and SQLite WAL concurrency. Runs automatically on push via `.github/workflows/ci.yml`.
- **Evals (`evals/run_eval.py`):** Runs end-to-end against `evals/dataset.json` (3 short synthetic SaaS contracts x 8 policy categories = 24 labeled cases, including tricky phrasing like `"fees paid during the 12 months preceding the claim"` and `"no automatic renewal"`). All 24/24 cases pass on `gemini-3.5-flash-lite` (with fallback to `gemini-3.5-flash` on 429/503 errors). This is a small regression check for prompt and rule changes rather than a real-world legal accuracy benchmark; a larger CUAD-based evaluation is planned for v2.

## Quick Start

### 1. Local Setup
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```
Set your `GEMINI_API_KEY` inside `.env` (leave `QDRANT_URL` and `DATABASE_URL` empty to use local Qdrant and SQLite automatically).

### 2. Start the App
```powershell
uvicorn app.main:app --reload
```
- Built-in Web UI: `http://127.0.0.1:8000/`
- Interactive Swagger API Docs: `http://127.0.0.1:8000/docs`

### 3. Run Tests & Evaluation
```powershell
pytest -v
python evals/run_eval.py
```

### 4. Run with Docker
```powershell
docker build -t contract-compliance-rag .
docker run --env-file .env -p 8000:8000 contract-compliance-rag
```

## Current Limitations & v2 Roadmap

This repository is an active v1 prototype built for B2B SaaS contract review. Known limitations and planned improvements:

- **Evaluation Coverage:** Current metrics come from a 24-case synthetic smoke suite; v2 will add a larger human-labeled real-world benchmark drawn from CUAD / public SaaS agreements.
- **Scanned PDFs & Complex Tables:** Text extraction currently uses `pypdf` and rejects image-only PDFs cleanly (`422`); v2 will add OCR / multimodal extraction for scanned contracts and dense pricing/liability tables.
- **Cross-Referenced Clauses:** Clauses that defer terms to another section (e.g., *"Subject to Section 14.3..."*) can span multiple chunks; v2 will add parent-document / section-level retrieval expansion.
- **Single-Node Defaults:** Local Qdrant disk storage and SQLite WAL work well for local dev and single-container demos, while multi-worker production scale requires hosted Qdrant + PostgreSQL and a background job queue for large contracts.

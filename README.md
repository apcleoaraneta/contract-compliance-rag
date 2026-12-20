# Contract Compliance RAG

A **v1 working prototype** FastAPI RAG system that ingests B2B SaaS legal contracts (PDF), retrieves relevant clauses using Hybrid Search (Qdrant dense vectors + BM25 + Reciprocal Rank Fusion), extracts structured findings with Google Gemini, enforces deterministic Python policy rules, and generates highlighted PDFs pinpointing each violation.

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

## Key Engineering Features

- **Hybrid Retrieval + RRF:** Combines batched Gemini dense embeddings (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) with paginated `BM25Okapi` keyword search fused via Reciprocal Rank Fusion so both semantic paraphrases and exact legal terms (`GDPR`, `CCPA`, `DPA`, `30 days`, `Delaware`) rank at the top.
- **Deterministic Policy Guardrails:** The LLM extracts clause values and verbatim excerpts into strict Pydantic `Literal` schemas (`ReviewResult`) under isolated `<contract_evidence>` prompt boundaries, while hardcoded deterministic Python rules in `app/review/rules.py` and `app/review/policy_engine.py` compute the final risk level so neither model drift nor embedded prompt injection can weaken thresholds.
- **Built-in Web UI:** Single-page compliance dashboard served directly at `/` with PDF drag-and-drop upload, 1-click bundled SaaS sample audits, live 3-step pipeline progress, and highlighted PDF downloads (no separate frontend build needed).
- **Real-World PDF Cleaning:** Normalizes `\xa0` non-breaking spaces and irregular line breaks found in real SEC/EDGAR and Word-exported legal PDFs before splitting at paragraph, sentence, or word boundaries.
- **Security & Reliability Controls:** Audited with a dedicated Red-Team / Blue-Team review covering `os.path.realpath` symlink and path-traversal containment, opaque UUID filenames on disk, scoped `_REVIEWED.pdf` downloads, `%PDF-` magic-byte and page/character/chunk limits, failed-ingest orphan cleanup, per-IP sliding-window rate limiting, UTF-8 constant-time `X-API-Key` verification, strict HTTP security headers (CSP, `X-Frame-Options`, `nosniff`, `Cache-Control: private, no-store`), SQLite WAL mode, clean Qdrant shutdown via FastAPI lifespan, and a non-root Docker image.

## Evaluation & Testing

### Synthetic Smoke Benchmark (`evals/run_eval.py`)
Measured against `evals/dataset.json` (3 short synthetic B2B SaaS contracts x 8 policy categories = 24 labeled cases covering a clean compliant contract, a high-risk trap contract, and edge-case phrasing such as `"fees paid during the 12 months preceding the claim"` and `"no automatic renewal"`):

| Metric | Score |
|---|---|
| Total Labeled Cases | 24 (TP=10, FP=0, TN=14, FN=0) |
| Precision | 100.0% |
| Recall | 100.0% |
| F1 Score | 100.0% |
| False-Alarm Rate | 0.0% |
| JSON Schema Pass Rate | 100.0% |

*Note: This 24-case suite is a controlled synthetic smoke test used for regression checks, not a claim of 100% real-world legal accuracy. Accuracy on longer, messier real-world agreements (cross-referenced clauses, multi-column layouts, or scanned pages) is expected to be lower; expanding to a larger real-world CUAD benchmark is planned for v2. Default model: `gemini-3.5-flash-lite` with automatic failover to `gemini-3.5-flash` on 429/503 errors.*

### Automated Test Suite (`pytest -v`)
- **52 offline unit, API security, and multi-threaded stress tests** covering chunking edge cases, PDF limits, hybrid RRF fusion, all 8 policy rules, prompt-injection boundaries, path/symlink traversal, rate limiting, orphan cleanup, and SQLite WAL concurrency.
- Runs automatically on every push and pull request via `.github/workflows/ci.yml`.

## Project Structure

```text
app/
├── main.py                  # FastAPI entry point, lifespan, CORS, security headers
├── config.py                # Centralized .env configuration
├── api/
│   └── routes.py            # Hardened REST endpoints and rate limiting
├── static/
│   └── index.html           # Built-in single-page review UI (served at /)
├── storage/
│   ├── database.py          # SQLAlchemy engine (Postgres or SQLite WAL fallback)
│   ├── models.py            # ORM tables (DBDocument, DBReview, DBReviewFinding)
│   └── vector_store.py      # Thread-safe Qdrant client (cloud or local disk)
├── documents/
│   ├── schemas.py           # Document and Chunk Pydantic models
│   ├── pdf_loader.py        # pypdf extractor with page and character caps
│   ├── chunker.py           # Whitespace normalization + boundary-aware chunker
│   └── annotator.py         # Atomic PyMuPDF PDF clause highlighter
├── rag/
│   ├── embeddings.py        # Batched Google GenAI embeddings (768 dims, retry backoff)
│   ├── indexer.py           # Chunk -> batch embed -> Qdrant upsert
│   ├── retriever.py         # Hybrid Qdrant + paginated BM25 + RRF retriever
│   └── prompt_builder.py    # System instruction + escaped <contract_evidence> prompt
└── review/
    ├── schemas.py           # Literal-constrained Finding and ReviewResult schemas
    ├── analyzer.py          # Gemini structured output caller with retries/fallback
    ├── rules.py             # Deterministic checkers for all 8 policy categories
    ├── policy_engine.py     # Exact-category deterministic risk override engine
    └── pipeline.py          # Query expansion, fail-closed parallel review runner
evals/
├── dataset.json             # 24 labeled B2B SaaS compliance test cases
├── run_eval.py              # Isolated end-to-end evaluation harness
└── results.json             # Latest benchmark report
tests/
├── unit/                    # Chunker, PDF loader, retriever, rules & policy tests
└── api/                     # Route security, auth, traversal, rate-limit & WAL tests
```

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

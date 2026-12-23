# Contract Compliance RAG

![Contract Compliance RAG UI](docs/ui-preview.png)

Upload a B2B SaaS contract PDF, check it against 8 common legal risk rules, and download a highlighted PDF pointing to each risky clause.

Every flagged clause comes with the verbatim excerpt, the contract value compared against policy, and the page number so you can verify it yourself instead of trusting an LLM summary.

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Add your `GEMINI_API_KEY` to `.env` (leave `QDRANT_URL` and `DATABASE_URL` empty to use local Qdrant and SQLite automatically), then start the server:

```powershell
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/` for the built-in web UI (includes bundled sample SaaS contracts you can run in one click), or `http://127.0.0.1:8000/docs` for the FastAPI Swagger docs.

With Docker:

```powershell
docker build -t contract-compliance-rag .
docker run --env-file .env -p 8000:8000 contract-compliance-rag
```

## How it works

**PDF ingestion and cleanup.** Uploaded PDFs are checked for `.pdf` extension, size cap, `%PDF-` magic bytes, and page/character limits before extraction with `pypdf`. Text goes through whitespace cleanup (real SEC/EDGAR and Word-exported legal PDFs are full of `\xa0` non-breaking spaces and broken line wraps) and boundary-aware chunking (1000 chars, 150 overlap). Chunks are embedded in batches with `gemini-embedding-001` (with retry backoff for 429/503 limits) and stored in Qdrant.

**Hybrid search across 8 categories.** Each review runs all 8 policy categories concurrently (governing law, liability cap, auto renewal, termination notice, confidentiality, assignment, data processing, and IP). For each category, the retriever expands legal synonyms and fuses Qdrant dense vector search with `BM25Okapi` keyword search using Reciprocal Rank Fusion (`k=60`) so both paraphrased clauses and exact terms (`GDPR`, `30 days`, `Delaware`, `2x`) surface near the top.

**LLM extraction, Python decisions.** Gemini (`gemini-3.5-flash-lite`, with automatic fallback to `gemini-3.5-flash`) extracts structured clause values and verbatim quotes into strict Pydantic schemas inside `<contract_evidence>` prompt boundaries. It does not decide the final risk level. Deterministic rules in `app/review/rules.py` and `app/review/policy_engine.py` enforce the actual thresholds (fail-closed) so model drift or prompt injection inside a contract cannot downgrade a violation.

**PDF highlighting and guardrails.** PyMuPDF highlights each violating quote directly on the original PDF and writes an atomic `_REVIEWED.pdf` for download. Files are saved under opaque UUID names with `os.path.realpath` containment checks, per-IP rate limiting, optional `X-API-Key` auth, strict HTTP security headers, SQLite WAL mode, and a non-root Docker image.

## Testing and evals

```powershell
pytest -v
python evals/run_eval.py
```

- **Automated tests (`pytest -v`):** 52 offline unit, API security, and concurrency tests covering chunking edge cases, PDF caps, RRF fusion, all 8 policy rules, prompt-injection boundaries, path traversal, rate limiting, orphan cleanup, and SQLite WAL writes. Runs on every push via `.github/workflows/ci.yml`.
- **Evals (`evals/run_eval.py`):** Runs end-to-end against `evals/dataset.json` (3 short synthetic SaaS contracts x 8 policy categories = 24 labeled cases, including tricky phrasing like `"fees paid during the 12 months preceding the claim"` and `"no automatic renewal"`). All 24/24 cases pass. This is strictly a small regression check for prompt and rule edits, not a real-world legal accuracy benchmark.

## Limitations

- **Hardcoded policies:** The 8 B2B SaaS rules currently live in Python (`app/review/rules.py`) rather than user-uploaded policy documents.
- **Small synthetic eval set:** The 24-case suite catches prompt and rule regressions, not edge cases in 60-page real agreements.
- **No OCR on scanned PDFs:** Text extraction uses `pypdf` and rejects image-only PDFs (`422`). Scanned contracts and dense multi-column tables require OCR or multimodal extraction.
- **Cross-referenced clauses:** Clauses that point to another section (such as *"Subject to Section 14.3..."*) can miss context without parent-document retrieval.
- **Single-node local defaults:** Local Qdrant disk storage and SQLite WAL work for local runs and single-container demos, while multi-worker deployments need hosted Qdrant, PostgreSQL, and a background job queue for large PDFs.

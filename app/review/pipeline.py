import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from sqlalchemy.orm import Session

from app import config
from app.rag.prompt_builder import build_review_prompt
from app.rag.retriever import retrieve_context
from app.review.analyzer import analyze_with_llm
from app.review.policy_engine import evaluate_findings
from app.review.schemas import Finding, SourceCitation
from app.storage.models import DBReview, DBReviewFinding

logger = logging.getLogger(__name__)

POLICIES_DIR = os.path.realpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "policies")
)

CATEGORY_POLICY_MAP = {
    "termination": "termination.md",
    "liability": "liability.md",
    "governing_law": "governing_law.md",
    "law": "governing_law.md",
    "jurisdiction": "governing_law.md",
    "auto_renewal": "auto_renewal.md",
    "renewal": "auto_renewal.md",
    "intellectual_property": "intellectual_property.md",
    "ip": "intellectual_property.md",
    "confidentiality": "confidentiality.md",
    "assignment": "assignment.md",
    "data_processing": "data_processing.md",
    "data": "data_processing.md",
    "dpa": "data_processing.md",
    "privacy": "data_processing.md",
}

CATEGORY_QUERIES = {
    "termination": "termination notice period, cancel agreement, prior written notice days, termination for convenience or cause",
    "liability": "limitation of liability, aggregate liability cap, maximum damages, unlimited liability, consequential damages",
    "governing_law": "governing law, jurisdiction, venue, choice of law, state or country courts",
    "auto_renewal": "automatic renewal, auto renew, renewal term, opt out notice period, subscription renewal",
    "intellectual_property": "intellectual property ownership, preexisting IP, background IP, license to deliverables, work made for hire",
    "confidentiality": "confidentiality, non-disclosure, NDA, survival period, perpetual or indefinite confidentiality obligations",
    "assignment": "assignment of agreement, transfer rights, change of control, merger or acquisition, prior written consent",
    "data_processing": "data processing addendum, DPA, personal data, PII, GDPR, CCPA, privacy and data protection",
}

ALL_CATEGORIES = [
    "termination",
    "liability",
    "governing_law",
    "auto_renewal",
    "intellectual_property",
    "confidentiality",
    "assignment",
    "data_processing",
]

_FALLBACK_LIABILITY_RE = re.compile(
    r"(?<!no\s)(?<!not\s)\b(unlimited\s+liability|uncapped\s+liability|uncapped|no\s+cap\s+on\s+liability)\b",
    re.IGNORECASE,
)
_FALLBACK_LIABILITY_NEG_RE = re.compile(
    r"\b(?:no|not|never)\s+(?:unlimited|uncapped)\b",
    re.IGNORECASE,
)
_FALLBACK_CONFIDENTIALITY_RE = re.compile(
    r"(?<!no\s)(?<!not\s)\b(in\s+perpetuity|indefinitely|perpetual\s+(?:confidentiality|non[- ]disclosure|obligations?))\b",
    re.IGNORECASE,
)
_FALLBACK_CONFIDENTIALITY_NEG_RE = re.compile(
    r"\b(?:no|not|never)\s+(?:in\s+perpetuity|indefinitely|perpetual)\b",
    re.IGNORECASE,
)


def resolve_canonical_category(category: str) -> Optional[str]:
    """Validates a category string against CATEGORY_POLICY_MAP and returns its canonical name."""
    if not isinstance(category, str) or not category.strip():
        return None
    norm = category.strip().lower().replace(" ", "_").replace("-", "_")
    policy_filename = CATEGORY_POLICY_MAP.get(norm)
    if not policy_filename:
        return None
    return policy_filename.removesuffix(".md")


def build_search_query(category: str) -> str:
    canonical = resolve_canonical_category(category)
    if canonical:
        return CATEGORY_QUERIES.get(canonical, category)
    return category


def get_policy_for_category(category: str) -> list[dict]:
    """Loads the validated policy file for a canonical category with realpath containment."""
    canonical = resolve_canonical_category(category)
    if canonical is None:
        raise ValueError(f"Unsupported review category: {category}")

    policy_filename = f"{canonical}.md"
    real_base = os.path.realpath(POLICIES_DIR)
    policy_path = os.path.realpath(os.path.join(real_base, policy_filename))
    if os.path.commonpath([real_base, policy_path]) != real_base:
        raise ValueError("Invalid policy file path")

    if os.path.isfile(policy_path):
        try:
            with open(policy_path, "r", encoding="utf-8") as f:
                content = f.read()
            return [{"filename": policy_filename, "text": content}]
        except Exception as exc:
            logger.warning("Failed to read policy file %s: %s", policy_path, exc)

    return retrieve_context(canonical, source_type="policy", top_k=1)


def _extract_matching_sentence(text: str, start: int, end: int) -> str:
    left = max(text.rfind(".", 0, start), text.rfind("\n", 0, start))
    sentence_start = left + 1 if left != -1 else 0
    right_dot = text.find(".", end)
    right_nl = text.find("\n", end)
    candidates = [idx + 1 for idx in (right_dot, right_nl) if idx != -1]
    sentence_end = min(candidates) if candidates else len(text)
    return text[sentence_start:sentence_end].strip()


def _deterministic_fallback_findings(
    document_id: str,
    canonical_category: str,
    contract_chunks: list[dict],
) -> list[Finding]:
    """Detects obvious high-risk clauses when the LLM returns an empty findings list."""
    findings: list[Finding] = []
    if canonical_category not in ("liability", "confidentiality"):
        return findings

    for chunk in contract_chunks:
        text = str(chunk.get("text") or "")
        if not text:
            continue
        page = chunk.get("page", "Unknown")
        chunk_id = str(chunk.get("chunk_id", "Unknown"))

        if canonical_category == "liability":
            match = _FALLBACK_LIABILITY_RE.search(text)
            if match:
                sentence = _extract_matching_sentence(text, match.start(), match.end())
                if not _FALLBACK_LIABILITY_NEG_RE.search(sentence):
                    findings.append(
                        Finding(
                            category="liability",
                            severity="CRITICAL",
                            issue="Deterministic safeguard detected unlimited or uncapped liability language",
                            contract_value=match.group(1),
                            contract_excerpt=sentence,
                            policy_requirement="Maximum: 2x contract value. Unlimited liability is prohibited.",
                            source=SourceCitation(document_id=document_id, page=page, chunk_id=chunk_id),
                            requires_review=True,
                        )
                    )
                    break

        elif canonical_category == "confidentiality":
            match = _FALLBACK_CONFIDENTIALITY_RE.search(text)
            if match:
                sentence = _extract_matching_sentence(text, match.start(), match.end())
                if not _FALLBACK_CONFIDENTIALITY_NEG_RE.search(sentence):
                    findings.append(
                        Finding(
                            category="confidentiality",
                            severity="MEDIUM",
                            issue="Deterministic safeguard detected indefinite or perpetual confidentiality obligation",
                            contract_value=match.group(1),
                            contract_excerpt=sentence,
                            policy_requirement="3 years post-termination",
                            source=SourceCitation(document_id=document_id, page=page, chunk_id=chunk_id),
                            requires_review=True,
                        )
                    )
                    break

    return findings


def run_single_review(
    db: Session,
    document_id: str,
    category: str,
    review_id: Optional[str] = None,
) -> dict:
    """End-to-end review pipeline for a single validated category."""
    canonical = resolve_canonical_category(category)
    if canonical is None:
        raise ValueError(f"Unsupported review category: {category}")

    policy_chunks = get_policy_for_category(canonical)
    search_query = build_search_query(canonical)
    contract_chunks = retrieve_context(search_query, source_type="contract", document_id=document_id, top_k=5)
    prompt = build_review_prompt(contract_chunks, policy_chunks, category=canonical)

    llm_result = analyze_with_llm(prompt)
    if not llm_result:
        raise RuntimeError(f"Failed to get valid analysis from LLM for category {canonical}")

    if not llm_result.findings and contract_chunks:
        fallback = _deterministic_fallback_findings(document_id, canonical, contract_chunks)
        if fallback:
            llm_result.findings.extend(fallback)

    final_result = evaluate_findings(llm_result)

    standalone_review = None
    active_review_id = review_id
    if active_review_id is None:
        try:
            standalone_review = DBReview(
                document_id=document_id,
                overall_risk=final_result.overall_risk,
                status="COMPLETED",
                llm_model=config.GEMINI_LLM_MODEL,
                embedding_model=config.GEMINI_EMBEDDING_MODEL,
            )
            db.add(standalone_review)
            db.commit()
            db.refresh(standalone_review)
            active_review_id = standalone_review.id
        except Exception:
            logger.exception("Failed to create DBReview for document %s category %s", document_id, canonical)
            db.rollback()

    findings_list = []
    for finding in final_result.findings:
        page_val = finding.source.page if finding.source else "Unknown"
        chunk_id_val = finding.source.chunk_id if finding.source else "Unknown"

        f_dict = {
            "category": finding.category,
            "severity": finding.severity,
            "issue": finding.issue,
            "contract_value": finding.contract_value,
            "contract_excerpt": getattr(finding, "contract_excerpt", "") or "",
            "policy_requirement": finding.policy_requirement,
            "page": page_val,
            "requires_review": finding.requires_review,
        }
        findings_list.append(f_dict)

        try:
            db_finding = DBReviewFinding(
                document_id=document_id,
                review_id=active_review_id,
                category=finding.category,
                severity=finding.severity,
                issue=finding.issue,
                contract_value=str(finding.contract_value),
                policy_requirement=str(finding.policy_requirement),
                page=str(page_val),
                chunk_id=str(chunk_id_val),
                requires_review=finding.requires_review,
                contract_excerpt=getattr(finding, "contract_excerpt", "") or "",
            )
            db.add(db_finding)
            db.commit()
        except Exception:
            logger.exception("Failed to persist finding for document %s category %s", document_id, canonical)
            db.rollback()

    return {
        "document_id": document_id,
        "review_id": active_review_id,
        "category_analyzed": canonical,
        "highest_risk": final_result.overall_risk,
        "findings": findings_list,
    }


def review_worker(doc_id: str, cat: str, review_id: Optional[str] = None):
    from app.storage.database import SessionLocal

    db = SessionLocal()
    try:
        return run_single_review(db, doc_id, cat, review_id=review_id)
    finally:
        db.close()


def run_all_reviews(document_id: str, categories: list = None) -> dict:
    """Runs reviews across all categories concurrently in parallel threads."""
    from app.storage.database import SessionLocal

    if not categories:
        selected_categories = list(ALL_CATEGORIES)
    else:
        selected_categories = []
        for cat in categories:
            canonical = resolve_canonical_category(cat)
            if canonical is None:
                raise ValueError(f"Unsupported review category: {cat}")
            selected_categories.append(canonical)

    parent_review_id = None
    db = SessionLocal()
    try:
        parent_review = DBReview(
            document_id=document_id,
            overall_risk="LOW",
            status="IN_PROGRESS",
            llm_model=config.GEMINI_LLM_MODEL,
            embedding_model=config.GEMINI_EMBEDDING_MODEL,
        )
        db.add(parent_review)
        db.commit()
        db.refresh(parent_review)
        parent_review_id = parent_review.id
    except Exception:
        logger.exception("Failed to create parent DBReview for document %s", document_id)
        db.rollback()
    finally:
        db.close()

    all_findings = []
    category_summaries = []
    overall_risks = []
    failed_categories = []

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(review_worker, document_id, cat, parent_review_id): cat
            for cat in selected_categories
        }
        for future in as_completed(futures):
            cat = futures[future]
            try:
                res = future.result()
                category_summaries.append(res)
                all_findings.extend(res.get("findings", []))
                overall_risks.append(res.get("highest_risk", "LOW"))
            except Exception:
                logger.exception("Error reviewing category %s for document %s", cat, document_id)
                failed_categories.append(cat)

    status = "PARTIAL_FAILURE" if failed_categories else "COMPLETED"

    if "CRITICAL" in overall_risks:
        highest = "CRITICAL"
    elif "HIGH" in overall_risks:
        highest = "HIGH"
    elif "MEDIUM" in overall_risks:
        highest = "MEDIUM"
    elif failed_categories:
        highest = "REVIEW_REQUIRED"
    else:
        highest = "LOW"

    if parent_review_id is not None:
        db = SessionLocal()
        try:
            parent_review = db.query(DBReview).filter(DBReview.id == parent_review_id).first()
            if parent_review:
                parent_review.overall_risk = highest
                parent_review.status = status
                db.commit()
        except Exception:
            logger.exception("Failed to finalize DBReview %s", parent_review_id)
            db.rollback()
        finally:
            db.close()

    return {
        "document_id": document_id,
        "review_id": parent_review_id,
        "status": status,
        "failed_categories": failed_categories,
        "overall_risk": highest,
        "total_findings": len(all_findings),
        "findings": all_findings,
        "categories": category_summaries,
    }

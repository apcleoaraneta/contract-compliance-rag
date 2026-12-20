from app.review.rules import (
    check_assignment,
    check_auto_renewal,
    check_confidentiality,
    check_data_processing,
    check_governing_law,
    check_intellectual_property,
    check_liability,
    check_termination,
)
from app.review.schemas import ReviewResult

RISK_LEVELS = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}

CATEGORY_RULE_DISPATCH = {
    "termination": check_termination,
    "termination_notice": check_termination,
    "liability": check_liability,
    "liability_cap": check_liability,
    "limitation_of_liability": check_liability,
    "governing_law": check_governing_law,
    "law": check_governing_law,
    "jurisdiction": check_governing_law,
    "choice_of_law": check_governing_law,
    "auto_renewal": check_auto_renewal,
    "renewal": check_auto_renewal,
    "automatic_renewal": check_auto_renewal,
    "intellectual_property": check_intellectual_property,
    "ip": check_intellectual_property,
    "confidentiality": check_confidentiality,
    "nda": check_confidentiality,
    "non_disclosure": check_confidentiality,
    "assignment": check_assignment,
    "data_processing": check_data_processing,
    "data": check_data_processing,
    "dpa": check_data_processing,
    "privacy": check_data_processing,
    "data_protection": check_data_processing,
}


def _normalize_category(category: str) -> str:
    return str(category or "").strip().lower().replace(" ", "_").replace("-", "_")


def evaluate_findings(result: ReviewResult) -> ReviewResult:
    """Applies deterministic rules to LLM findings using exact normalized category dispatch."""
    highest_risk = "LOW"

    for finding in result.findings:
        norm_cat = _normalize_category(finding.category)
        c_val = str(finding.contract_value or "N/A")
        p_val = str(finding.policy_requirement or "N/A")

        is_violation = False
        raw_severity = str(finding.severity).upper() if finding.severity else "LOW"
        calculated_severity = raw_severity if raw_severity in RISK_LEVELS else "LOW"

        rule_fn = CATEGORY_RULE_DISPATCH.get(norm_cat)
        if rule_fn is not None:
            is_violation, calculated_severity = rule_fn(c_val, p_val)

        finding.requires_review = is_violation
        finding.severity = calculated_severity

        if RISK_LEVELS.get(calculated_severity, 1) > RISK_LEVELS.get(highest_risk, 1):
            highest_risk = calculated_severity

    result.overall_risk = highest_risk
    return result

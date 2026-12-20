import re
from typing import Optional

MAX_TERMINATION_DAYS = 30
MAX_LIABILITY_MULTIPLIER = 2.0
MAX_LIABILITY_PERCENT = 200.0

_SILENT_VALUES = {"", "n/a", "none"}

_DURATION_RE = re.compile(
    r"(\d+(?:\.\d+)?)[\s-]+(?:(?:calendar|business|working)[\s-]+)?"
    r"(years?|yrs?|months?|mos?|weeks?|wks?|days?)\b",
    re.IGNORECASE,
)

_MULTIPLIER_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:x|times)\b", re.IGNORECASE)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)

_US_JURISDICTIONS = (
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado",
    "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho",
    "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana",
    "maine", "maryland", "massachusetts", "michigan", "minnesota",
    "mississippi", "missouri", "montana", "nebraska", "nevada",
    "new hampshire", "new jersey", "new mexico", "new york",
    "north carolina", "north dakota", "ohio", "oklahoma", "oregon",
    "pennsylvania", "rhode island", "south carolina", "south dakota",
    "tennessee", "texas", "utah", "vermont", "virginia", "washington",
    "west virginia", "wisconsin", "wyoming",
    "district of columbia", "washington dc",
    "united states", "usa",
)

_US_JURISDICTION_RE = re.compile(
    r"(?:\b(?:"
    + "|".join(re.escape(name) for name in _US_JURISDICTIONS)
    + r")\b|\bwashington,?\s+d\.c\.(?=\W|$)|\bu\.s\.(?:a\.)?(?=\W|$))",
    re.IGNORECASE,
)

_NON_US_EXPLICIT_RE = re.compile(
    r"(?:\boutside\s+the\s+(?:united\s+states\b|u\.s\.(?:a\.)?(?=\W|$))"
    r"|\bnon[- ]u\.?s\.?(?=\W|$)|\binternational\b|\brepublic\s+of\s+georgia\b)",
    re.IGNORECASE,
)


def _is_silent(val: str) -> bool:
    return "silent" in val or "not addressed" in val or val in _SILENT_VALUES


def extract_multiplier(value_str: Optional[str]) -> float:
    matches = _MULTIPLIER_RE.findall(value_str or "")
    return max((float(m) for m in matches), default=0.0)


def extract_days(value_str: Optional[str]) -> int:
    """Extracts the maximum duration in days from strings containing days, weeks, months, or years."""
    text = value_str or ""
    if not text.strip():
        return 0

    durations: list[int] = []
    for raw_num, raw_unit in _DURATION_RE.findall(text):
        num = float(raw_num)
        unit = raw_unit.lower()
        if unit.startswith(("year", "yr")):
            durations.append(int(round(num * 365)))
        elif unit.startswith(("month", "mo")):
            durations.append(int(round(num * 30)))
        elif unit.startswith(("week", "wk")):
            durations.append(int(round(num * 7)))
        else:
            durations.append(int(round(num)))

    if durations:
        return max(durations)

    bare_numbers = re.findall(r"\d+", text)
    return max((int(n) for n in bare_numbers), default=0)


def check_termination(contract_val: str, policy_val: str) -> tuple[bool, str]:
    """Returns (is_violation, risk_level). Authoritative maximum: 30 days."""
    c_val = (contract_val or "").strip().lower()
    if _is_silent(c_val):
        return False, "LOW"

    c_days = extract_days(contract_val)
    if c_days > MAX_TERMINATION_DAYS:
        return True, "HIGH"
    return False, "LOW"


def check_liability(contract_val: str, policy_val: str) -> tuple[bool, str]:
    """Returns (is_violation, risk_level). Authoritative maximum: 2x (200%). Unlimited prohibited."""
    c_val = (contract_val or "").strip().lower()
    if _is_silent(c_val):
        return False, "LOW"

    if re.search(r"\bunlimited\b", c_val) and not re.search(r"\b(?:not|no)\s+unlimited\b", c_val):
        return True, "CRITICAL"

    uncapped_patterns = (
        r"\buncapped\b",
        r"\bno\s+(?:liability\s+)?cap\b",
        r"\bwithout\s+(?:any\s+)?limit(?:ation)?\b",
        r"\bnot\s+capped\b",
        r"\bno\s+limit(?:ation)?\s+on\s+liability\b",
        r"\b(?:treble|triple)\b",
    )
    if any(re.search(pat, c_val) for pat in uncapped_patterns):
        return True, "CRITICAL"

    percentages = [float(p) for p in _PERCENT_RE.findall(c_val)]
    if any(p > MAX_LIABILITY_PERCENT for p in percentages):
        return True, "CRITICAL"

    c_multiplier = extract_multiplier(c_val)
    if c_multiplier > MAX_LIABILITY_MULTIPLIER:
        return True, "CRITICAL"
    return False, "LOW"


def check_governing_law(contract_val: str, policy_val: str) -> tuple[bool, str]:
    c_val = (contract_val or "").strip().lower()
    if _is_silent(c_val):
        return False, "LOW"
    if _NON_US_EXPLICIT_RE.search(c_val):
        return True, "HIGH"
    if _US_JURISDICTION_RE.search(c_val):
        return False, "LOW"
    return True, "HIGH"


def check_auto_renewal(contract_val: str, policy_val: str) -> tuple[bool, str]:
    c_val = (contract_val or "").strip().lower()
    if _is_silent(c_val):
        return False, "LOW"

    negated_renewal = re.search(
        r"\b(?:no|not|never|without|does\s+not|do\s+not|will\s+not|shall\s+not|non)\b"
        r"[\s-]*(?:auto(?:matic(?:ally)?)?[\s-]+(?:\w+[\s-]+){0,2})?"
        r"(?:renew(?:al|s|ing)?|evergreen)\b(?!\s+(?:fee|notice|period|term))",
        c_val,
    )
    if negated_renewal or "manual renewal only" in c_val:
        return False, "LOW"

    positive_patterns = (
        r"\bevergreen\b",
        r"\bauto[\s-]*renew(?:al|s|ing)?\b",
        r"\bauto(?:matic(?:ally)?)?\b.{0,30}\brenew(?:al|s|ing)?\b",
        r"\brenew(?:al|s|ing)?\b.{0,20}\bauto(?:matic(?:ally)?)?\b",
    )
    if any(re.search(pat, c_val) for pat in positive_patterns):
        return True, "MEDIUM"
    return False, "LOW"


def check_intellectual_property(contract_val: str, policy_val: str) -> tuple[bool, str]:
    c_val = (contract_val or "").strip().lower()
    if _is_silent(c_val):
        return False, "LOW"

    if re.search(r"\b(?:not|no)\s+(?:a\s+)?work\s+(?:made\s+)?for\s+hire\b", c_val):
        return False, "LOW"
    if re.search(r"\b(?:client|customer)\s+(?:does|shall|will)\s+not\s+own\b", c_val):
        return False, "LOW"

    violation_patterns = (
        r"\bclient\s+owns\b",
        r"\bcustomer\s+owns\b",
        r"\bassigns?\s+all\s+rights\b",
        r"\bwork\s+(?:made\s+)?for\s+hire\b",
        r"\btransfers?\s+all\s+(?:ip|intellectual\s+property)\b",
        r"\bassigns?\s+all\s+(?:ip|intellectual\s+property)\b",
    )
    if any(re.search(pat, c_val) for pat in violation_patterns):
        return True, "CRITICAL"
    return False, "LOW"


def check_confidentiality(contract_val: str, policy_val: str) -> tuple[bool, str]:
    c_val = (contract_val or "").strip().lower()
    if _is_silent(c_val):
        return False, "LOW"

    if re.search(
        r"\b(?:not|no|never)\s+(?:indefinite(?:ly)?|perpetual(?:ly)?|in\s+perpetuity|forever)\b",
        c_val,
    ):
        return False, "LOW"

    violation_patterns = (
        r"\bindefinite(?:ly)?\b",
        r"\bperpetual(?:ly)?\b",
        r"\bin\s+perpetuity\b",
        r"\bforever\b",
        r"\bwithout\s+expiration\b",
        r"\bno\s+expiration\b",
        r"\bnever\s+expires?\b",
    )
    if any(re.search(pat, c_val) for pat in violation_patterns):
        return True, "MEDIUM"
    return False, "LOW"


def check_assignment(contract_val: str, policy_val: str) -> tuple[bool, str]:
    c_val = (contract_val or "").strip().lower()
    if _is_silent(c_val):
        return False, "LOW"

    if re.search(r"\bno\s+(?:prior\s+)?(?:written\s+)?(?:consent|approval)\s+(?:is\s+)?required\b", c_val):
        return False, "LOW"

    prohibition_patterns = (
        r"\b(?:prohibited|forbidden|not\s+permitted|may\s+not|cannot|shall\s+not|no\s+assignment)\b"
        r".{0,45}\bwithout\s+(?:prior\s+)?(?:written\s+)?(?:consent|approval)\b",
        r"\b(?:consent|approval)\s+(?:is\s+)?(?:strictly\s+)?required\b",
        r"\brequires?\s+(?:prior\s+)?(?:written\s+)?(?:consent|approval)\b",
    )
    if any(re.search(pat, c_val) for pat in prohibition_patterns):
        return True, "HIGH"

    if re.search(r"\bwithout\s+(?:prior\s+)?(?:written\s+)?(?:consent|approval)\b", c_val):
        return False, "LOW"
    if re.search(r"\bfreely\s+assign", c_val):
        return False, "LOW"

    if re.search(r"\bprior\s+written\s+(?:consent|approval)\b", c_val):
        return True, "HIGH"
    if ("consent" in c_val or "approval" in c_val) and "required" in c_val:
        return True, "HIGH"
    return False, "LOW"


def check_data_processing(contract_val: str, policy_val: str) -> tuple[bool, str]:
    c_val = (contract_val or "").strip().lower()
    if _is_silent(c_val):
        return False, "LOW"

    violation_patterns = (
        r"\bno\s+dpa\b",
        r"\bmissing\s+(?:a\s+)?dpa\b",
        r"\blacks?\s+(?:a\s+)?dpa\b",
        r"\blacking\s+(?:a\s+)?dpa\b",
        r"\bwithout\s+(?:a\s+)?dpa\b",
        r"\bwithout\s+(?:a\s+)?data\s+processing\b",
        r"\bdoes\s+not\s+comply\b",
        r"\bnon[- ]compliant\b",
        r"\bnot\s+compliant\b",
        r"\bno\s+data\s+protection\b",
        r"\blacks?\s+data\s+protection\b",
        r"\bno\s+gdpr\b",
        r"\bno\s+ccpa\b",
    )
    if any(re.search(pat, c_val) for pat in violation_patterns):
        return True, "CRITICAL"
    return False, "LOW"

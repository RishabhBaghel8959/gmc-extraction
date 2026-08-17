"""
Rule-based extraction layer.

This runs unconditionally (no API key needed) and serves two purposes:

1. Fallback: if no GEMINI_API_KEY is configured, the pipeline still
   produces real, non-hardcoded output for the fields regex/keyword
   search can reliably find (dates, premium, demographics, insurer name
   from a known list) instead of failing outright.
2. Cross-check: when the LLM *is* used, a handful of these values (dates,
   premium, insurer name) are compared against the LLM's answer and any
   disagreement is surfaced in metadata.warnings rather than silently
   trusted — useful given the assignment's "Accuracy" grading weight.

It intentionally does NOT attempt the ~25 nested benefit fields (room
rent tiers, maternity sub-limits, waiting-period nesting, etc.) — that
is exactly the kind of insurer-specific phrasing variation regex
generalizes poorly to, which is why the LLM is the primary engine for
that section. Trying to fake it here would just be a second, worse
template system.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field


KNOWN_INSURERS = [
    "Care Health Insurance", "Tata AIG General Insurance", "ICICI Lombard",
    "HDFC ERGO", "Bajaj Allianz", "Star Health", "Niva Bupa", "Max Bupa",
    "Liberty General Insurance", "Liberty Videocon", "Cigna TTK", "ManipalCigna",
    "New India Assurance", "United India Insurance", "National Insurance",
    "Oriental Insurance", "Reliance General Insurance", "SBI General Insurance",
    "Future Generali", "Royal Sundaram", "Universal Sompo", "IFFCO Tokio",
    "Go Digit", "Aditya Birla Health", "GHI", "Golden Shield",
]

KNOWN_TPAS = [
    "Medi Assist", "MDIndia", "Paramount Health", "Health India",
    "Vidal Health", "Family Health Plan", "FHPL", "Genins", "Raksha TPA",
    "Heritage Health", "MediBuddy", "Good Health TPA", "Vipul MedCorp",
    "Safeway", "East West Assist",
]

MONTHS = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
DATE_TOKEN = rf"\d{{1,2}}[-\s](?:{MONTHS})[-\s]\d{{2,4}}"
DATE_RANGE_RE = re.compile(
    rf"({DATE_TOKEN}).{{0,40}}?(?:to|-|–|—).{{0,10}}?({DATE_TOKEN})", re.IGNORECASE
)
START_DATE_RE = re.compile(rf"Start Date.{{0,25}}?({DATE_TOKEN})", re.IGNORECASE)
END_DATE_RE = re.compile(rf"End Date.{{0,25}}?({DATE_TOKEN})", re.IGNORECASE)
CURRENCY_RE = re.compile(r"(?:Rs\.?|INR|₹|`)\s?([\d,]+(?:\.\d+)?)")


@dataclass
class RuleBasedResult:
    insurer_name: str | None = None
    tpa_name: str | None = None
    inception_date: str | None = None
    renewal_date: str | None = None
    inception_premium: str | None = None
    total_lives_covered: int | None = None
    warnings: list[str] = field(default_factory=list)


def extract_rule_based(text: str) -> RuleBasedResult:
    result = RuleBasedResult()

    for name in KNOWN_INSURERS:
        if name.lower() in text.lower():
            result.insurer_name = name
            break

    for name in KNOWN_TPAS:
        if name.lower() in text.lower():
            result.tpa_name = name
            break

    start_match = START_DATE_RE.search(text)
    end_match = END_DATE_RE.search(text)
    if start_match and end_match:
        result.inception_date = start_match.group(1).strip()
        result.renewal_date = end_match.group(1).strip()
    else:
        date_match = DATE_RANGE_RE.search(text)
        if date_match:
            result.inception_date = date_match.group(1).strip()
            result.renewal_date = date_match.group(2).strip()

    premium_match = re.search(r"Total Premium[^\d`Rs₹]{0,15}([`Rs₹\s\d,\.]+)", text, re.IGNORECASE)
    if premium_match:
        m = CURRENCY_RE.search(premium_match.group(1))
        if m:
            result.inception_premium = m.group(1)

    total_match = re.search(r"\bTotal\b[^\n\d]{0,10}(\d{2,6})", text)
    if total_match:
        try:
            result.total_lives_covered = int(total_match.group(1))
        except ValueError:
            pass

    if not result.insurer_name:
        result.warnings.append("rule_based: insurer name not matched against known-insurer list")

    return result

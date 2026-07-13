"""Line-of-business normalization (human strings -> slugs)."""
from __future__ import annotations

EO_SLUG = "professional_liability"

# Ordered so multi-word synonyms win over their substrings.
_NORMALIZATIONS: list[tuple[tuple[str, ...], str]] = [
    (
        (
            "errors & omissions",
            "errors and omissions",
            "e&o",
            "eo",
            "professional liability",
            "professional_liability",
        ),
        "professional_liability",
    ),
    (("general liability", "general_liability"), "general_liability"),
    (("cyber liability", "cyber", "cyber_liability"), "cyber_liability"),
    (("property",), "property"),
    (
        ("management liability", "d&o", "directors & officers", "management_liability"),
        "management_liability",
    ),
]

LOB_SLUGS = {slug for _, slug in _NORMALIZATIONS}


def normalize_line_of_business(raw: str) -> str:
    """Return the canonical slug for a human line-of-business string."""
    if raw is None:
        raise ValueError("line of business is required")
    key = raw.strip().lower()
    for synonyms, slug in _NORMALIZATIONS:
        if key in synonyms:
            return slug
    raise ValueError(f"unknown line of business: {raw!r}")

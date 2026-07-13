from __future__ import annotations

import pytest

from broker_retrieval_bench.gold.normalization import (
    EO_SLUG,
    LOB_SLUGS,
    normalize_line_of_business,
)


@pytest.mark.parametrize(
    "raw,slug",
    [
        ("E&O", "professional_liability"),
        ("errors & omissions", "professional_liability"),
        ("Professional Liability", "professional_liability"),
        ("General Liability", "general_liability"),
        ("Cyber Liability", "cyber_liability"),
        ("Property", "property"),
        ("Management Liability", "management_liability"),
        ("D&O", "management_liability"),
        ("professional_liability", "professional_liability"),
    ],
)
def test_normalize_line_of_business(raw, slug):
    assert normalize_line_of_business(raw) == slug


def test_unknown_lob_raises():
    with pytest.raises(ValueError):
        normalize_line_of_business("space insurance")


def test_eo_slug_and_slugs_set():
    assert EO_SLUG == "professional_liability"
    assert EO_SLUG in LOB_SLUGS
    assert LOB_SLUGS == {
        "professional_liability",
        "general_liability",
        "cyber_liability",
        "property",
        "management_liability",
    }

"""Deterministic user-query templates for the four task families."""
from __future__ import annotations

import random

LOB_LABELS: dict[str, str] = {
    "professional_liability": "E&O",
    "general_liability": "General Liability",
    "cyber_liability": "Cyber Liability",
    "property": "Property",
    "management_liability": "Management Liability",
}

_LOB_SYNONYMS: dict[str, list[str]] = {
    "professional_liability": [
        "E&O",
        "professional liability",
        "professional indemnity",
    ],
}

_LOSS_SYNONYMS = ["loss run", "loss history", "claims history"]
_RECENCY_SYNONYMS = ["current", "active", "renewal"]


def _rng(rng: random.Random | None) -> random.Random:
    return rng if rng is not None else random.Random(0)


def _lob_synonym(lob: str | None, lob_label: str, rng: random.Random) -> str:
    if lob in _LOB_SYNONYMS:
        return rng.choice(_LOB_SYNONYMS[lob])
    return lob_label


def render_submission_context_query(
    *,
    client_name: str,
    year: int,
    lob_label: str,
    lob: str | None = None,
    rng: random.Random | None = None,
) -> str:
    r = _rng(rng)
    lob_syn = _lob_synonym(lob, lob_label, r)
    loss_syn = r.choice(_LOSS_SYNONYMS)
    recency_syn = r.choice(_RECENCY_SYNONYMS)
    return (
        f"Prepare the {year} {lob_syn} renewal context for {client_name}. "
        f"Find the {recency_syn} policy, latest {loss_syn}, questionnaire, CRM record, "
        f"and relevant carrier requirements."
    )


def render_missing_document_query(
    *,
    client_name: str,
    year: int,
    lob_label: str,
    lob: str | None = None,
    rng: random.Random | None = None,
) -> str:
    r = _rng(rng)
    loss_syn = r.choice(_LOSS_SYNONYMS)
    return (
        f"Which {lob_label} document is missing for the {year} submission for "
        f"{client_name}? Check against the carrier requirements and current policy, "
        f"and identify whether the {loss_syn}, questionnaire, or CRM record is absent."
    )


def render_current_version_query(
    *,
    client_name: str,
    year: int,
    lob_label: str,
    lob: str | None = None,
    rng: random.Random | None = None,
) -> str:
    r = _rng(rng)
    lob_syn = _lob_synonym(lob, lob_label, r)
    loss_syn = r.choice(_LOSS_SYNONYMS)
    recency_syn = r.choice(_RECENCY_SYNONYMS)
    return (
        f"Find the {recency_syn} {lob_syn} policy and {recency_syn} {loss_syn} for {client_name}. "
        f"Ignore old drafts, archived policies, and stale loss runs."
    )


def render_entity_disambiguation_query(
    *,
    client_name: str,
    year: int,
    lob_label: str,
    legal_name: str,
    lob: str | None = None,
    rng: random.Random | None = None,
) -> str:
    r = _rng(rng)
    lob_syn = _lob_synonym(lob, lob_label, r)
    return (
        f"Find the {year} {lob_syn} submission documents for the insured entity "
        f"{legal_name}. Avoid parent company, subsidiary, or similar-name documents."
    )

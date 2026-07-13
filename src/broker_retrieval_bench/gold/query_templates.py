"""Deterministic user-query templates for the four task families."""
from __future__ import annotations

LOB_LABELS: dict[str, str] = {
    "professional_liability": "E&O",
    "general_liability": "General Liability",
    "cyber_liability": "Cyber Liability",
    "property": "Property",
    "management_liability": "Management Liability",
}


def render_submission_context_query(*, client_name: str, year: int, lob_label: str) -> str:
    return (
        f"Prepare the {year} {lob_label} renewal context for {client_name}. "
        f"Find the current policy, latest loss history, questionnaire, CRM record, "
        f"and relevant carrier requirements."
    )


def render_missing_document_query(*, client_name: str, year: int, lob_label: str) -> str:
    return (
        f"Check what is already available for the {year} {lob_label} submission for "
        f"{client_name}, and identify whether the current policy, loss history, "
        f"questionnaire, and CRM record are present."
    )


def render_current_version_query(*, client_name: str, year: int, lob_label: str) -> str:
    return (
        f"Find the current {lob_label} policy and current loss history for {client_name}. "
        f"Ignore old drafts, archived policies, and stale loss runs."
    )


def render_entity_disambiguation_query(
    *, client_name: str, year: int, lob_label: str, legal_name: str
) -> str:
    return (
        f"Find the {year} {lob_label} submission documents for the insured entity "
        f"{legal_name}. Avoid parent company, subsidiary, or similar-name documents."
    )

"""Shared deterministic workspace fixtures for gold tests."""
from __future__ import annotations

from datetime import date
from datetime import datetime

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.models import (
    BrokerAccount,
    Carrier,
    ClientCompany,
    CRMRecord,
    Document,
    DocumentFormat,
    DocumentType,
    EmailMessage,
    EmailThread,
    Policy,
    SourceSystem,
    Workspace,
)


def _cfg() -> Config:
    return Config(
        openrouter_api_key="test-key",
        text_model="test/model",
        nb_customers=2,
        nb_files_per_customer=5,
        random_seed=42,
        nb_retrieval_tasks=50,
    )


def _doc(
    document_id: str,
    *,
    dtype: DocumentType,
    client_id: str,
    account_id: str | None,
    fmt: DocumentFormat = DocumentFormat.PDF,
    source: SourceSystem = SourceSystem.DRIVE,
    is_current_version: bool = True,
    noise_tags: list[str] | None = None,
    policy_id: str | None = None,
    is_duplicate_of: str | None = None,
    path: str | None = None,
) -> Document:
    return Document(
        document_id=document_id,
        source_system=source,
        path=path or f"synthetic_workspace/drive/{document_id}.pdf",
        format=fmt,
        document_type=dtype,
        client_id=client_id,
        account_id=account_id,
        policy_id=policy_id,
        is_current_version=is_current_version,
        is_duplicate_of=is_duplicate_of,
        noise_tags=noise_tags or [],
        content_summary=f"summary for {document_id}",
    )


def build_tiny_workspace() -> Workspace:
    novasys = ClientCompany(
        client_id="client_novasys",
        legal_name="NovaSys Consulting Ltd",
        trading_name="NovaSys",
        company_number="NS-1",
        jurisdiction="ON",
        industry="consulting",
        declared_activity="IT consulting",
        actual_activity="IT consulting",
        annual_revenue=5_000_000,
        employee_count=40,
        country="CA",
    )
    acme = ClientCompany(
        client_id="client_acme",
        legal_name="Acme Corp",
        trading_name="Acme",
        company_number="AC-1",
        jurisdiction="ON",
        industry="manufacturing",
        declared_activity="manufacturing",
        actual_activity="manufacturing",
        annual_revenue=12_000_000,
        employee_count=120,
        country="CA",
    )
    carrier = Carrier(
        carrier_id="carrier_abc",
        name="ABC Insurance",
        market_type="E&S",
        appetite_notes="E&O for tech consultancies",
        required_fields=["revenue"],
        required_documents=["policy", "loss_run"],
        sensitive_activity_rules=[],
    )
    novasys_acct = BrokerAccount(
        account_id="acct_novasys_2026",
        client_id="client_novasys",
        assigned_broker="broker_jane",
        renewal_year=2026,
        active_lines=["E&O"],
        current_carrier="carrier_abc",
        target_carriers=["carrier_abc"],
        crm_status="renewal",
        internal_notes="",
    )
    acme_acct = BrokerAccount(
        account_id="acct_acme_2026",
        client_id="client_acme",
        assigned_broker="broker_jane",
        renewal_year=2026,
        active_lines=["General Liability"],
        current_carrier="carrier_abc",
        target_carriers=["carrier_abc"],
        crm_status="renewal",
        internal_notes="",
    )
    policy_current = Policy(
        policy_id="policy_novasys_2026",
        client_id="client_novasys",
        carrier_id="carrier_abc",
        product="E&O",
        effective_date=date(2026, 1, 1),
        expiry_date=date(2027, 1, 1),
        limits={"each_claim": 1_000_000},
        deductible=5_000,
        is_current_version=True,
        version_label="current",
    )
    policy_stale = Policy(
        policy_id="policy_novasys_2025",
        client_id="client_novasys",
        carrier_id="carrier_abc",
        product="E&O",
        effective_date=date(2025, 1, 1),
        expiry_date=date(2026, 1, 1),
        limits={"each_claim": 1_000_000},
        deductible=5_000,
        is_current_version=False,
        version_label="2025",
    )
    policy_cyber = Policy(
        policy_id="policy_novasys_cyber_2026",
        client_id="client_novasys",
        carrier_id="carrier_abc",
        product="Cyber Liability",
        effective_date=date(2026, 1, 1),
        expiry_date=date(2027, 1, 1),
        limits={"each_claim": 1_000_000},
        deductible=5_000,
        is_current_version=True,
        version_label="current",
    )
    crm = CRMRecord(
        crm_record_id="crm_novasys_2026",
        client_id="client_novasys",
        account_id="acct_novasys_2026",
        revenue=5_000_000,
        employee_count=40,
        declared_activity="IT consulting",
        renewal_date=date(2027, 1, 1),
        last_contact_date=date(2026, 6, 1),
        notes="",
        source_freshness="fresh",
    )
    msg = EmailMessage(
        message_id="msg_1",
        **{"from": "underwriter@abc.com"},
        to=["broker_jane@broker.com"],
        date=datetime(2026, 6, 2, 10, 0),
        body="Renewal questions for NovaSys.",
    )
    thread = EmailThread(
        thread_id="thread_novasys_recent",
        client_id="client_novasys",
        account_id="acct_novasys_2026",
        subject="NovaSys E&O renewal",
        participants=["broker_jane@broker.com", "underwriter@abc.com"],
        messages=[msg],
        created_at=datetime(2026, 6, 2, 10, 0),
        updated_at=datetime(2026, 6, 2, 10, 0),
    )
    documents = [
        _doc("doc_policy_novasys_2026_current", dtype=DocumentType.POLICY, client_id="client_novasys", account_id="acct_novasys_2026", policy_id="policy_novasys_2026"),
        _doc("doc_policy_novasys_2025_stale", dtype=DocumentType.POLICY, client_id="client_novasys", account_id="acct_novasys_2026", policy_id="policy_novasys_2025", is_current_version=False, noise_tags=["stale_version"]),
        _doc("doc_policy_novasys_2025_duplicate", dtype=DocumentType.POLICY, client_id="client_novasys", account_id="acct_novasys_2026", policy_id="policy_novasys_2025", is_duplicate_of="doc_policy_novasys_2025_stale", noise_tags=["duplicate"]),
        _doc("doc_loss_run_novasys_2026_current", dtype=DocumentType.LOSS_RUN, client_id="client_novasys", account_id="acct_novasys_2026"),
        _doc("doc_questionnaire_novasys_2026_current", dtype=DocumentType.QUESTIONNAIRE, client_id="client_novasys", account_id="acct_novasys_2026", policy_id="policy_novasys_2026"),
        _doc("doc_crm_record_novasys_2026", dtype=DocumentType.CRM_RECORD, client_id="client_novasys", account_id="acct_novasys_2026", source=SourceSystem.CRM),
        _doc("doc_email_thread_novasys_recent", dtype=DocumentType.EMAIL_THREAD, client_id="client_novasys", account_id="acct_novasys_2026", source=SourceSystem.GMAIL, fmt=DocumentFormat.EML),
        _doc("doc_registry_extract_novasys_current", dtype=DocumentType.REGISTRY_EXTRACT, client_id="client_novasys", account_id=None, source=SourceSystem.REGISTRY),
        _doc("doc_carrier_requirements_generic_eo", dtype=DocumentType.CARRIER_REQUIREMENTS, client_id=None, account_id=None, source=SourceSystem.CARRIER_PORTAL, noise_tags=["distractor"]),
        _doc("doc_policy_novasys_cyber_2026", dtype=DocumentType.POLICY, client_id="client_novasys", account_id="acct_novasys_2026", policy_id="policy_novasys_cyber_2026", noise_tags=["wrong_entity"]),
        _doc("doc_policy_novasys_parent_company_2026", dtype=DocumentType.POLICY, client_id="client_novasys_parent", account_id="acct_novasys_2026", noise_tags=["wrong_entity"]),
        _doc("doc_policy_acme_2026_current", dtype=DocumentType.POLICY, client_id="client_acme", account_id="acct_acme_2026"),
        _doc("doc_loss_run_acme_2026_current", dtype=DocumentType.LOSS_RUN, client_id="client_acme", account_id="acct_acme_2026"),
        _doc("doc_crm_record_acme_2026", dtype=DocumentType.CRM_RECORD, client_id="client_acme", account_id="acct_acme_2026", source=SourceSystem.CRM),
    ]
    return Workspace(
        config=_cfg(),
        carriers=[carrier],
        clients=[novasys, acme],
        accounts=[novasys_acct, acme_acct],
        policies=[policy_current, policy_stale, policy_cyber],
        crm_records=[crm],
        email_threads=[thread],
        documents=documents,
    )


def build_empty_workspace() -> Workspace:
    return Workspace(config=_cfg())

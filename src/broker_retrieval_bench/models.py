"""Pydantic domain models for the synthetic brokerage workspace."""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from broker_retrieval_bench.config import Config


class SourceSystem(str, Enum):
    GMAIL = "gmail"
    DRIVE = "drive"
    CRM = "crm"
    CARRIER_PORTAL = "carrier_portal"
    REGISTRY = "registry"


class DocumentFormat(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    XLSX = "xlsx"
    CSV = "csv"
    MD = "md"
    EML = "eml"
    JSON = "json"
    YAML = "yaml"


class DocumentType(str, Enum):
    POLICY = "policy"
    LOSS_RUN = "loss_run"
    QUESTIONNAIRE = "questionnaire"
    REGISTRY_EXTRACT = "registry_extract"
    CARRIER_REQUIREMENTS = "carrier_requirements"
    EMAIL_THREAD = "email_thread"
    CRM_RECORD = "crm_record"
    CRM_EXPORT = "crm_export"
    NOTE = "note"


class ClientCompany(BaseModel):
    client_id: str
    legal_name: str
    trading_name: str
    company_number: str
    jurisdiction: str
    industry: str
    declared_activity: str
    actual_activity: str
    annual_revenue: int
    employee_count: int
    country: str


class Carrier(BaseModel):
    carrier_id: str
    name: str
    market_type: str
    appetite_notes: str
    required_fields: list[str]
    required_documents: list[str]
    sensitive_activity_rules: list[str]


class BrokerAccount(BaseModel):
    account_id: str
    client_id: str
    assigned_broker: str
    renewal_year: int
    active_lines: list[str]
    current_carrier: str
    target_carriers: list[str]
    crm_status: str
    internal_notes: str


class Policy(BaseModel):
    policy_id: str
    client_id: str
    carrier_id: str
    product: str
    effective_date: date
    expiry_date: date
    limits: dict[str, int]
    deductible: int
    retroactive_date: date | None = None
    is_current_version: bool = True
    version_label: str = "current"


class CRMRecord(BaseModel):
    crm_record_id: str
    client_id: str
    account_id: str
    revenue: int
    employee_count: int
    declared_activity: str
    renewal_date: date
    last_contact_date: date
    notes: str
    source_freshness: str  # "fresh" | "stale"


class EmailMessage(BaseModel):
    message_id: str
    from_: str = Field(alias="from")
    to: list[str]
    date: datetime
    body: str

    model_config = {"populate_by_name": True}


class EmailThread(BaseModel):
    thread_id: str
    client_id: str
    account_id: str
    subject: str
    participants: list[str]
    messages: list[EmailMessage]
    attachment_document_ids: list[str] = []
    created_at: datetime
    updated_at: datetime


class Document(BaseModel):
    document_id: str
    source_system: SourceSystem
    path: str
    format: DocumentFormat
    document_type: DocumentType
    client_id: str | None = None
    account_id: str | None = None
    carrier_id: str | None = None
    policy_id: str | None = None
    created_at: datetime | None = None
    effective_date: date | None = None
    expiry_date: date | None = None
    version_id: str | None = None
    is_current_version: bool = True
    is_duplicate_of: str | None = None
    is_distractor: bool = False
    noise_tags: list[str] = []
    content_summary: str = ""
    # transient generation outputs (not part of manifest contract):
    payload: dict[str, Any] | None = None
    text: str | None = None


class Workspace(BaseModel):
    config: Config
    carriers: list[Carrier] = []
    clients: list[ClientCompany] = []
    accounts: list[BrokerAccount] = []
    policies: list[Policy] = []
    crm_records: list[CRMRecord] = []
    email_threads: list[EmailThread] = []
    documents: list[Document] = []

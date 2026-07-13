import pytest
from pydantic import ValidationError

from broker_retrieval_bench.models import (
    ClientCompany, BrokerAccount, Carrier, Policy, CRMRecord,
    EmailThread, Document, Workspace, DocumentFormat, SourceSystem,
)


def test_client_company_required_fields():
    c = ClientCompany(
        client_id="client_acme", legal_name="Acme Ltd", trading_name="Acme",
        company_number="1234567", jurisdiction="UK", industry="Software",
        declared_activity="SaaS", actual_activity="SaaS",
        annual_revenue=5_000_000, employee_count=42, country="UK",
    )
    assert c.client_id == "client_acme"


def test_document_defaults():
    d = Document(
        document_id="doc_1", source_system=SourceSystem.DRIVE,
        path="synthetic_workspace/drive/x.pdf", format=DocumentFormat.PDF,
        document_type="policy", client_id="client_acme",
    )
    assert d.is_current_version is True
    assert d.is_duplicate_of is None
    assert d.is_distractor is False
    assert d.noise_tags == []
    assert d.payload is None and d.text is None


def test_workspace_accepts_empty_graph(base_env):
    from broker_retrieval_bench.config import Config
    ws = Workspace(config=Config.from_env(base_env))
    assert ws.clients == [] and ws.documents == []

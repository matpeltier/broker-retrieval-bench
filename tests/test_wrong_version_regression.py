"""End-to-end regression test for stale same-LOB wrong-version detection.

Phase A moved stale same-LOB E&O policies from distractor to forbidden_documents
for current_version_retrieval / submission_context_assembly / entity_disambiguation.
This test proves the full pipeline surfaces a wrong-version truth when a stale
policy is ranked first.
"""
from __future__ import annotations

from datetime import date

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.gold.generator import GoldTaskGenerator
from broker_retrieval_bench.gold.normalization import EO_SLUG
from broker_retrieval_bench.models import (
    BrokerAccount,
    Carrier,
    ClientCompany,
    Document,
    DocumentFormat,
    DocumentType,
    Policy,
    SourceSystem,
    Workspace,
)
from broker_retrieval_bench.retrieval.metrics import has_wrong_version_at_10
from broker_retrieval_bench.retrieval.models import RetrievedDocument


def _build_minimal_eo_workspace() -> Workspace:
    cfg = Config(
        openrouter_api_key="test-key",
        text_model="test/model",
        nb_customers=1,
        nb_files_per_customer=4,
        random_seed=42,
        nb_retrieval_tasks=4,
    )
    client = ClientCompany(
        client_id="client_atlas",
        legal_name="Atlas Consulting Ltd",
        trading_name="Atlas Consulting",
        company_number="AT-1",
        jurisdiction="ON",
        industry="consulting",
        declared_activity="IT consulting",
        actual_activity="IT consulting",
        annual_revenue=3_000_000,
        employee_count=25,
        country="CA",
    )
    carrier = Carrier(
        carrier_id="carrier_harbor",
        name="Harbor Mutual",
        market_type="E&S",
        appetite_notes="E&O for consultancies",
        required_fields=["revenue"],
        required_documents=["policy", "loss_run"],
        sensitive_activity_rules=[],
    )
    account = BrokerAccount(
        account_id="acct_atlas_2026",
        client_id="client_atlas",
        assigned_broker="broker_jane",
        renewal_year=2026,
        active_lines=["E&O"],
        current_carrier="carrier_harbor",
        target_carriers=["carrier_harbor"],
        crm_status="renewal",
        internal_notes="",
    )
    policy_current = Policy(
        policy_id="policy_atlas_2026",
        client_id="client_atlas",
        carrier_id="carrier_harbor",
        product="E&O",
        effective_date=date(2026, 1, 1),
        expiry_date=date(2027, 1, 1),
        limits={"each_claim": 1_000_000},
        deductible=5_000,
        is_current_version=True,
        version_label="current",
    )
    policy_stale = Policy(
        policy_id="policy_atlas_2025",
        client_id="client_atlas",
        carrier_id="carrier_harbor",
        product="E&O",
        effective_date=date(2025, 1, 1),
        expiry_date=date(2026, 1, 1),
        limits={"each_claim": 1_000_000},
        deductible=5_000,
        is_current_version=False,
        version_label="2025",
    )
    documents = [
        Document(
            document_id="doc_policy_atlas_2026_current",
            source_system=SourceSystem.DRIVE,
            path="synthetic_workspace/drive/doc_policy_atlas_2026_current.pdf",
            format=DocumentFormat.PDF,
            document_type=DocumentType.POLICY,
            client_id="client_atlas",
            account_id="acct_atlas_2026",
            policy_id="policy_atlas_2026",
            is_current_version=True,
            noise_tags=[],
            content_summary="Current E&O policy.",
        ),
        Document(
            document_id="doc_policy_atlas_2025_stale",
            source_system=SourceSystem.DRIVE,
            path="synthetic_workspace/drive/doc_policy_atlas_2025_stale.pdf",
            format=DocumentFormat.PDF,
            document_type=DocumentType.POLICY,
            client_id="client_atlas",
            account_id="acct_atlas_2026",
            policy_id="policy_atlas_2025",
            is_current_version=False,
            noise_tags=["stale_version"],
            content_summary="Stale E&O policy.",
        ),
        Document(
            document_id="doc_loss_run_atlas_2026",
            source_system=SourceSystem.DRIVE,
            path="synthetic_workspace/drive/doc_loss_run_atlas_2026.pdf",
            format=DocumentFormat.PDF,
            document_type=DocumentType.LOSS_RUN,
            client_id="client_atlas",
            account_id="acct_atlas_2026",
            is_current_version=True,
            noise_tags=[],
            content_summary="2026 loss run.",
        ),
        Document(
            document_id="doc_questionnaire_atlas_2026",
            source_system=SourceSystem.DRIVE,
            path="synthetic_workspace/drive/doc_questionnaire_atlas_2026.pdf",
            format=DocumentFormat.PDF,
            document_type=DocumentType.QUESTIONNAIRE,
            client_id="client_atlas",
            account_id="acct_atlas_2026",
            is_current_version=True,
            noise_tags=[],
            content_summary="2026 questionnaire.",
        ),
    ]
    return Workspace(
        config=cfg,
        carriers=[carrier],
        clients=[client],
        accounts=[account],
        policies=[policy_current, policy_stale],
        crm_records=[],
        email_threads=[],
        documents=documents,
    )


def test_end_to_end_stale_eo_policy_surfaces_wrong_version():
    ws = _build_minimal_eo_workspace()
    dataset = GoldTaskGenerator().generate(ws, requested_count=4, seed=42)

    cv_tasks = [t for t in dataset.tasks if t.task_family == "current_version_retrieval" and t.line_of_business == EO_SLUG]
    assert cv_tasks, "no current_version_retrieval E&O task generated"
    task = cv_tasks[0]

    stale_doc_id = "doc_policy_atlas_2025_stale"
    assert stale_doc_id in task.forbidden_documents, (
        f"stale E&O policy not forbidden in {task.task_id}; forbidden={task.forbidden_documents}"
    )

    retrieved = [
        RetrievedDocument(
            document_id=stale_doc_id,
            rank=1,
            score=1.0,
            path="x",
            source_system="drive",
            document_type="policy",
            line_of_business=EO_SLUG,
            is_current_version=False,
            noise_tags=["stale_version"],
        ),
        RetrievedDocument(
            document_id="doc_policy_atlas_2026_current",
            rank=2,
            score=0.9,
            path="y",
            source_system="drive",
            document_type="policy",
            line_of_business=EO_SLUG,
            is_current_version=True,
            noise_tags=[],
        ),
    ]

    assert has_wrong_version_at_10(retrieved, task) is True

import json
from types import SimpleNamespace

import httpx
import pytest

from datetime import date

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.generation import content
from broker_retrieval_bench.generation.content import ContentGenerator, ContentGenerationError
from broker_retrieval_bench.models import Document, DocumentFormat, DocumentType, Policy, SourceSystem


class FakeResponse:
    def __init__(self, content): self._content = content.encode()
    def raise_for_status(self): pass
    @property
    def content(self): return self._content
    def json(self): return json.loads(self._content.decode())


def _ws(base_env, **over):
    env = {**base_env, **over}
    return Config.from_env(env)


@pytest.mark.asyncio
async def test_structured_doc_gets_payload(base_env, monkeypatch):
    doc = Document(document_id="d1", source_system=SourceSystem.DRIVE,
                   path="x.pdf", format=DocumentFormat.PDF, document_type=DocumentType.POLICY,
                   client_id="c1", account_id="a1", carrier_id="car1", policy_id="p1")
    ws = SimpleNamespace(config=_ws(base_env), documents=[doc], clients=[], accounts=[],
                         carriers=[], policies=[], crm_records=[], email_threads=[],
                         email_threads_lookup={}, clients_by_id={}, accounts_by_id={},
                         policies_by_id={}, carriers_by_id={}, crm_by_account={})

    async def fake_call(client, d, workspace):
        d.payload = {"insurer": "X", "insured": "Y", "product": "E&O",
                     "effective_date": "2026-01-01", "expiry_date": "2026-12-31",
                     "limits_each_claim": 1000000, "limits_aggregate": 2000000,
                     "deductible": 10000, "retroactive_date": "2024-01-01",
                     "covered_activities": ["SaaS"], "exclusions": ["x"], "broker_contact": "b"}

    monkeypatch.setattr(ContentGenerator, "_generate_one", fake_call)
    ws = await ContentGenerator.generate_all(ws)
    assert ws.documents[0].payload is not None


@pytest.mark.asyncio
async def test_failure_after_retries_raises(base_env, monkeypatch):
    doc = Document(document_id="d2", source_system=SourceSystem.DRIVE,
                   path="x.pdf", format=DocumentFormat.PDF, document_type=DocumentType.POLICY,
                   client_id="c1")
    ws = SimpleNamespace(config=_ws(base_env, GEN_CONCURRENCY="1"), documents=[doc],
                         clients=[], accounts=[], carriers=[], policies=[], crm_records=[],
                         email_threads=[])

    async def always_fail(client, d, workspace):
        raise ContentGenerationError("nope")

    monkeypatch.setattr(ContentGenerator, "_generate_one", always_fail)
    with pytest.raises(ContentGenerationError):
        await ContentGenerator.generate_all(ws)


def _make_workspace(random_seed: int = 42, **overrides):
    cfg = Config(
        openrouter_api_key="test-key",
        text_model="test/model",
        random_seed=random_seed,
    )
    cfg = cfg.model_copy(update=overrides)
    return SimpleNamespace(
        config=cfg,
        clients=[],
        accounts=[],
        carriers=[],
        policies=[],
        crm_records=[],
        email_threads=[],
    )


def test_facts_for_includes_terminology_for_eo_policy():
    policy = Policy(
        policy_id="p1",
        client_id="c1",
        carrier_id="car1",
        product="E&O",
        effective_date=date(2026, 1, 1),
        expiry_date=date(2026, 12, 31),
        limits={"each_claim": 1_000_000},
        deductible=5_000,
        is_current_version=True,
    )
    ws = _make_workspace()
    ws.policies = [policy]
    doc = Document(
        document_id="d1",
        source_system=SourceSystem.DRIVE,
        path="x.pdf",
        format=DocumentFormat.PDF,
        document_type=DocumentType.POLICY,
        client_id="c1",
        policy_id="p1",
    )
    facts = content._facts_for(doc, ws)
    assert "terminology:" in facts
    assert any(term in facts for term in ("E&O", "professional liability", "professional indemnity"))
    assert any(term in facts for term in ("loss run", "loss history", "claims history"))
    assert any(term in facts for term in ("current", "active", "renewal"))


def test_facts_for_terminology_is_deterministic_per_document():
    policy = Policy(
        policy_id="p1",
        client_id="c1",
        carrier_id="car1",
        product="E&O",
        effective_date=date(2026, 1, 1),
        expiry_date=date(2026, 12, 31),
        limits={"each_claim": 1_000_000},
        deductible=5_000,
        is_current_version=True,
    )
    ws = _make_workspace(random_seed=123)
    ws.policies = [policy]
    doc = Document(
        document_id="d_deterministic",
        source_system=SourceSystem.DRIVE,
        path="x.pdf",
        format=DocumentFormat.PDF,
        document_type=DocumentType.POLICY,
        client_id="c1",
        policy_id="p1",
    )
    a = content._facts_for(doc, ws)
    b = content._facts_for(doc, ws)
    assert a == b


def test_facts_for_terminology_uses_canonical_label_for_non_eo():
    policy = Policy(
        policy_id="p1",
        client_id="c1",
        carrier_id="car1",
        product="General Liability",
        effective_date=date(2026, 1, 1),
        expiry_date=date(2026, 12, 31),
        limits={"each_claim": 1_000_000},
        deductible=5_000,
        is_current_version=True,
    )
    ws = _make_workspace()
    ws.policies = [policy]
    doc = Document(
        document_id="d1",
        source_system=SourceSystem.DRIVE,
        path="x.pdf",
        format=DocumentFormat.PDF,
        document_type=DocumentType.POLICY,
        client_id="c1",
        policy_id="p1",
    )
    facts = content._facts_for(doc, ws)
    assert 'use "General Liability" for the product name' in facts


def test_facts_for_no_terminology_without_policy():
    ws = _make_workspace()
    doc = Document(
        document_id="d1",
        source_system=SourceSystem.CRM,
        path="x.yaml",
        format=DocumentFormat.YAML,
        document_type=DocumentType.CRM_RECORD,
        client_id="c1",
    )
    facts = content._facts_for(doc, ws)
    assert "terminology:" not in facts


@pytest.mark.asyncio
async def test_temperature_zero_fallback_to_nearest_zero(monkeypatch):
    policy = Policy(
        policy_id="p1",
        client_id="c1",
        carrier_id="car1",
        product="E&O",
        effective_date=date(2026, 1, 1),
        expiry_date=date(2026, 12, 31),
        limits={"each_claim": 1_000_000},
        deductible=5_000,
        is_current_version=True,
    )
    ws = _make_workspace()
    ws.policies = [policy]
    doc = Document(
        document_id="d_temp",
        source_system=SourceSystem.DRIVE,
        path="x.pdf",
        format=DocumentFormat.PDF,
        document_type=DocumentType.POLICY,
        client_id="c1",
        policy_id="p1",
    )
    valid_payload = {
        "insurer": "X", "insured": "Y", "product": "E&O",
        "effective_date": "2026-01-01", "expiry_date": "2026-12-31",
        "limits_each_claim": 1_000_000, "limits_aggregate": 2_000_000,
        "deductible": 10_000, "retroactive_date": "2024-01-01",
        "covered_activities": ["SaaS"], "exclusions": ["x"], "broker_contact": "b",
    }
    calls = []

    async def fake_call(client, model, prompt, json_mode, *, temperature=0.0):
        calls.append(temperature)
        if len(calls) == 1:
            request = httpx.Request("POST", "http://example.com/chat/completions")
            response = httpx.Response(400, text='{"error":"temperature: 0 is not supported"}')
            raise httpx.HTTPStatusError("temperature error", request=request, response=response)
        return json.dumps(valid_payload)

    monkeypatch.setattr(ContentGenerator, "_call_model", fake_call)
    await ContentGenerator._generate_one(httpx.AsyncClient(), doc, ws)
    assert doc.payload == valid_payload
    assert calls == [0.0, 0.0001]

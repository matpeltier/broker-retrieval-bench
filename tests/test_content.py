import json
from types import SimpleNamespace

import httpx
import pytest

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.generation.content import ContentGenerator, ContentGenerationError
from broker_retrieval_bench.models import Document, DocumentFormat, DocumentType, SourceSystem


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
async def test_structured_doc_gets_payload(base_env):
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

    ContentGenerator._generate_one = fake_call
    ws = await ContentGenerator.generate_all(ws)
    assert ws.documents[0].payload is not None


@pytest.mark.asyncio
async def test_failure_after_retries_raises(base_env):
    doc = Document(document_id="d2", source_system=SourceSystem.DRIVE,
                   path="x.pdf", format=DocumentFormat.PDF, document_type=DocumentType.POLICY,
                   client_id="c1")
    ws = SimpleNamespace(config=_ws(base_env, GEN_CONCURRENCY="1"), documents=[doc],
                         clients=[], accounts=[], carriers=[], policies=[], crm_records=[],
                         email_threads=[])

    async def always_fail(client, d, workspace):
        raise ContentGenerationError("nope")

    ContentGenerator._generate_one = always_fail
    with pytest.raises(ContentGenerationError):
        await ContentGenerator.generate_all(ws)

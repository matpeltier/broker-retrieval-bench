"""Tests that structured-generation prompts are type-explicit and retry with feedback."""
import asyncio
import inspect
import json
from importlib.resources import files
from types import SimpleNamespace

import httpx
import pytest

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.generation import content
from broker_retrieval_bench.generation.content import ContentGenerator
from broker_retrieval_bench.models import Document, DocumentFormat, DocumentType, SourceSystem

PROMPTS_DIR = files("broker_retrieval_bench") / "seed" / "prompts"

# Capture the real method at import time so earlier tests that patch
# ContentGenerator._generate_one (e.g. tests/test_content.py) do not leak into
# this test.
_REAL_GENERATE_ONE = ContentGenerator._generate_one

_STRUCTURED = {
    DocumentType.POLICY: content._PolicyPayload,
    DocumentType.LOSS_RUN: content._LossRunPayload,
    DocumentType.QUESTIONNAIRE: content._QuestionnairePayload,
    DocumentType.REGISTRY_EXTRACT: content._RegistryPayload,
    DocumentType.CARRIER_REQUIREMENTS: content._CarrierReqPayload,
}


def _config() -> Config:
    return Config(
        openrouter_api_key="test-key",
        text_model="deepseek/deepseek-v4-flash",
        openrouter_base_url="https://openrouter.ai/api/v1",
    )


@pytest.mark.parametrize("doc_type,payload", list(_STRUCTURED.items()))
def test_prompt_mentions_every_structured_field(doc_type: DocumentType, payload) -> None:
    """Every field of the pydantic payload schema must be named in the prompt."""
    name = content._prompt_name(doc_type)
    prompt_text = (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")
    field_names = set(payload.model_fields.keys())
    missing = field_names - {w for w in prompt_text.replace("-", " ").split() if w in field_names}
    assert not missing, f"Prompt {name}.md does not mention fields: {missing}"


def _bad_response() -> httpx.Response:
    body = {
        "choices": [{"message": {"role": "assistant", "content": json.dumps({
            "insurer": "Insurer", "insured": "Insured", "product": "PI",
            "effective_date": "2026-01-01", "expiry_date": "2027-01-01",
            "limits_each_claim": 1000000, "limits_aggregate": 2000000, "deductible": 5000,
            "retroactive_date": None,
            "covered_activities": "Software development",   # WRONG: string not list
            "exclusions": ["x"],
            "broker_contact": "Jane Smith"
        })}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    return httpx.Response(200, json=body)


def _good_response() -> httpx.Response:
    body = {
        "choices": [{"message": {"role": "assistant", "content": json.dumps({
            "insurer": "Insurer", "insured": "Insured", "product": "PI",
            "effective_date": "2026-01-01", "expiry_date": "2027-01-01",
            "limits_each_claim": 1000000, "limits_aggregate": 2000000, "deductible": 5000,
            "retroactive_date": None,
            "covered_activities": ["Software development"],
            "exclusions": ["x"],
            "broker_contact": "Jane Smith, jane@example.com"
        })}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    return httpx.Response(200, json=body)


def test_validation_error_feedback_augments_retry_prompt(monkeypatch):
    # Restore the real _generate_one in case another test patched it.
    monkeypatch.setattr(ContentGenerator, "_generate_one", _REAL_GENERATE_ONE)
    sent_prompts = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_prompts.append(body["messages"][0]["content"])
        if len(sent_prompts) == 1:
            return _bad_response()
        return _good_response()

    transport = httpx.MockTransport(handler)

    doc = Document(
        document_id="test-policy",
        source_system=SourceSystem.DRIVE,
        path="policy.pdf",
        format=DocumentFormat.PDF,
        document_type=DocumentType.POLICY,
    )
    workspace = SimpleNamespace(config=_config())

    # Simplify workspace construction; _generate_one only needs deterministic facts.
    monkeypatch.setattr(
        content, "_facts_for", lambda doc, ws: "document_type=policy\ndocument_id=test-policy\n"
    )

    async def run():
        async with httpx.AsyncClient(
            base_url="https://openrouter.ai/api/v1",
            transport=transport,
            headers={"Authorization": "Bearer test-key", "Content-Type": "application/json"},
        ) as client:
            await ContentGenerator._generate_one(client, doc, workspace)
            return doc

    result_doc = asyncio.run(run())

    assert "failed JSON validation" not in sent_prompts[0]
    assert "failed JSON validation" in sent_prompts[1]
    assert result_doc.payload is not None
    assert result_doc.payload["covered_activities"] == ["Software development"]

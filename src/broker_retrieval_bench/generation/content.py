"""OpenRouter-backed content generation with strict JSON validation and retries."""
from __future__ import annotations

import asyncio
import hashlib
import json
from importlib.resources import files

import httpx
from pydantic import BaseModel, ValidationError

from broker_retrieval_bench.models import Document, DocumentType, Workspace
from broker_retrieval_bench.rng import make_rng

PROMPTS_DIR = files("broker_retrieval_bench") / "seed" / "prompts"

_MAX_RETRIES = 3
_TIMEOUT = 60.0

_STRUCTURED = {
    DocumentType.POLICY, DocumentType.LOSS_RUN, DocumentType.QUESTIONNAIRE,
    DocumentType.REGISTRY_EXTRACT, DocumentType.CARRIER_REQUIREMENTS,
}

_PREFILLED = {DocumentType.CRM_RECORD, DocumentType.CRM_EXPORT}


class ContentGenerationError(Exception):
    pass


class _PolicyPayload(BaseModel):
    insurer: str; insured: str; product: str
    effective_date: str; expiry_date: str
    limits_each_claim: int; limits_aggregate: int; deductible: int
    retroactive_date: str | None
    covered_activities: list[str]; exclusions: list[str]; broker_contact: str


class _LossRunPayload(BaseModel):
    insured: str; product: str; period: str
    total_claims: int; total_incurred: int
    claim_entries: list[dict]


class _QuestionnairePayload(BaseModel):
    insured: str; fiscal_year_revenue: int; employee_count: int
    services_description: str; prior_claims: bool; signature_name: str


class _RegistryPayload(BaseModel):
    legal_name: str; company_number: str; registered_address: str
    directors: list[str]; status: str


class _CarrierReqPayload(BaseModel):
    carrier: str; product: str
    required_fields: list[str]; required_documents: list[str]
    sensitive_activities: list[str]; notes: str


_VALIDATORS = {
    DocumentType.POLICY: _PolicyPayload,
    DocumentType.LOSS_RUN: _LossRunPayload,
    DocumentType.QUESTIONNAIRE: _QuestionnairePayload,
    DocumentType.REGISTRY_EXTRACT: _RegistryPayload,
    DocumentType.CARRIER_REQUIREMENTS: _CarrierReqPayload,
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


class ContentGenerator:
    @staticmethod
    async def generate_all(workspace: Workspace) -> Workspace:
        sem = asyncio.Semaphore(workspace.config.gen_concurrency)
        timeout = httpx.Timeout(_TIMEOUT)
        headers = {
            "Authorization": f"Bearer {workspace.config.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(base_url=workspace.config.openrouter_base_url, timeout=timeout, headers=headers) as client:
            async def run(doc: Document):
                async with sem:
                    await ContentGenerator._generate_one(client, doc, workspace)
            to_generate = [d for d in workspace.documents if d.document_type not in _PREFILLED]
            await asyncio.gather(*(run(d) for d in to_generate))
        return workspace

    @staticmethod
    async def _generate_one(client: httpx.AsyncClient, doc: Document, workspace: Workspace) -> None:
        facts = _facts_for(doc, workspace)
        template = (PROMPTS_DIR / f"{_prompt_name(doc.document_type)}.md").read_text()
        base_prompt = template.replace("{facts}", facts)
        structured = doc.document_type in _STRUCTURED
        last_err: Exception | None = None
        prompt = base_prompt
        temperature = 0.0
        for _ in range(_MAX_RETRIES):
            try:
                content = await ContentGenerator._call_model(
                    client, workspace.config.text_model, prompt, structured, temperature=temperature
                )
                if structured:
                    model = _VALIDATORS[doc.document_type]
                    parsed = model.model_validate(json.loads(content)).model_dump()
                    doc.payload = parsed
                else:
                    doc.text = content
                return
            except (ValidationError, json.JSONDecodeError) as exc:
                # Surface the validation error so the LLM can self-correct on retry.
                last_err = exc
                problem = exc.json() if isinstance(exc, ValidationError) else str(exc)
                prompt = (
                    f"{base_prompt}\n\n"
                    f"Your previous attempt failed JSON validation with this error:\n"
                    f"{problem}\n"
                    "Please regenerate STRICT JSON that conforms to the expected field types above."
                )
            except httpx.HTTPStatusError as exc:
                last_err = exc
                response = exc.response
                response_text = response.text if response is not None else ""
                if response is not None and response.status_code == 400 and "temperature" in response_text.lower():
                    # Some providers reject temperature=0; retry with a negligible positive value.
                    temperature = 0.0001
                    continue
            except (ContentGenerationError, httpx.HTTPError, KeyError, IndexError, TypeError) as exc:
                last_err = exc
        raise ContentGenerationError(f"failed to generate {doc.document_id}: {last_err}")

    @staticmethod
    async def _call_model(
        client: httpx.AsyncClient, model: str, prompt: str, json_mode: bool, *, temperature: float = 0.0
    ) -> str:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        resp = await client.post(f"{str(client.base_url).rstrip('/')}/chat/completions", json=body)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


def _prompt_name(dt: DocumentType) -> str:
    return {
        DocumentType.POLICY: "policy",
        DocumentType.LOSS_RUN: "loss_run",
        DocumentType.QUESTIONNAIRE: "questionnaire",
        DocumentType.REGISTRY_EXTRACT: "registry_extract",
        DocumentType.CARRIER_REQUIREMENTS: "carrier_requirements",
        DocumentType.EMAIL_THREAD: "email_thread",
        DocumentType.NOTE: "crm_note",
        DocumentType.CRM_RECORD: "crm_note",
        DocumentType.CRM_EXPORT: "crm_note",
    }[dt]


def _facts_for(doc: Document, ws: Workspace) -> str:
    lines = [f"document_type={doc.document_type.value}", f"document_id={doc.document_id}"]
    client = next((c for c in ws.clients if c.client_id == doc.client_id), None)
    if client:
        lines += [f"insured={client.legal_name}", f"industry={client.industry}",
                  f"declared_activity={client.declared_activity}",
                  f"annual_revenue={client.annual_revenue}", f"employee_count={client.employee_count}",
                  f"country={client.country}"]
    policy = next((p for p in ws.policies if p.policy_id == doc.policy_id), None) if doc.policy_id else None
    if policy:
        lines += [f"product={policy.product}", f"effective_date={policy.effective_date}",
                  f"expiry_date={policy.expiry_date}", f"limits={policy.limits}",
                  f"deductible={policy.deductible}",
                  f"retroactive_date={policy.retroactive_date}"]
        terminology = _terminology_line(doc, policy, ws)
        if terminology:
            lines.append(terminology)
    carrier = next((c for c in ws.carriers if c.carrier_id == doc.carrier_id), None) if doc.carrier_id else None
    if carrier:
        lines += [f"carrier={carrier.name}", f"appetite_notes={carrier.appetite_notes}"]
    return "\n".join(lines)


def _terminology_line(doc: Document, policy, ws: Workspace) -> str | None:
    """Return a deterministic terminology hint for docs tied to a policy."""
    from broker_retrieval_bench.gold.normalization import normalize_line_of_business

    try:
        lob = normalize_line_of_business(policy.product)
    except ValueError:
        return None

    doc_seed = int(hashlib.sha256(doc.document_id.encode("utf-8")).hexdigest(), 16) % (2**32)
    rng = make_rng(ws.config.random_seed + doc_seed)

    lob_syn = rng.choice(_LOB_SYNONYMS[lob]) if lob in _LOB_SYNONYMS else policy.product
    loss_syn = rng.choice(_LOSS_SYNONYMS)
    recency_syn = rng.choice(_RECENCY_SYNONYMS)
    return (
        f'terminology: use "{lob_syn}" for the product name; '
        f'use "{loss_syn}" for the loss data section; '
        f'describe the policy as "{recency_syn}".'
    )

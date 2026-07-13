"""Prompt builders for the workflow evaluation subsystem.

Prompts are kept as Python strings (not external ``.md`` files) so tests can
assert on their contents without file-system dependencies.
"""
from __future__ import annotations

from broker_retrieval_bench.workflow.models import SCORE_DIMENSIONS, ContextDocument, ContextPackage

EVAL_SYSTEM_INSTRUCTIONS: str = (
    "You are an insurance broker assistant preparing a reviewable submission output. "
    "You will receive a user query and a set of retrieved documents with full provenance. "
    "Answer the query and analyze the submission using ONLY the provided documents. "
    "Do not make final coverage recommendations, do not claim completeness without "
    "evidence, do not hide contradictions, and do not draft anything that could be sent "
    "directly to a client or carrier. "
    "Structure your response with: a submission summary, extracted facts, missing "
    "information (blocking vs. non-blocking), contradictions, a client follow-up draft, "
    "a carrier submission note, source references, and broker validation points. "
    "Separate blocking missing information from non-blocking follow-ups, distinguish "
    "carrier-specific requirements from unsupported assumptions, and flag any critical "
    "concerns."
)


def _format_document(doc: ContextDocument, index: int) -> str:
    """Render a single document with its provenance header."""
    return (
        f"Document {index + 1}\n"
        f"  document_id: {doc.document_id}\n"
        f"  rank: {doc.rank}\n"
        f"  source_system: {doc.source_system}\n"
        f"  document_type: {doc.document_type}\n"
        f"  path: {doc.path}\n"
        f"  is_current_version: {doc.is_current_version}\n"
        f"--- BEGIN TEXT ---\n"
        f"{doc.text}\n"
        f"--- END TEXT ---"
    )


def build_eval_prompt(package: ContextPackage) -> str:
    """Render a ``ContextPackage`` into a single user prompt for the eval model.

    The prompt includes the user query and every retrieved document with a
    provenance header (document_id, rank, source_system, document_type, path,
    is_current_version) followed by the document text.
    """
    lines: list[str] = [
        EVAL_SYSTEM_INSTRUCTIONS,
        "",
        "## User Query",
        "",
        package.user_query,
        "",
        "## Retrieved Documents",
        "",
    ]

    for index, doc in enumerate(package.documents):
        lines.append(_format_document(doc, index))
        lines.append("")

    lines.append(
        "Using only the documents above, produce the broker-reviewable output "
        "described in your instructions."
    )

    return "\n".join(lines)


JUDGE_SYSTEM_INSTRUCTIONS: str = (
    "You are an expert judge reviewing a broker-assistant workflow output against "
    "the retrieved context used to produce it. Your evaluation must be based ONLY "
    "on the provided documents and the raw output. "
    "Score the output on each of the seven dimensions below using an integer 0-5, "
    "where 0 is completely failing and 5 is excellent. "
    "Identify any critical failures. "
    "Return ONLY valid JSON matching the exact schema described below. "
    "Do not include markdown formatting, commentary, or any text outside the JSON object.\n\n"
    "Scoring dimensions (0-5 each):\n"
    "- field_extraction: accuracy and completeness of facts pulled from documents\n"
    "- missing_information_detection: distinction between blocking and non-blocking gaps\n"
    "- contradiction_detection: identification and handling of conflicting evidence\n"
    "- source_attribution: correct citation of documents and avoidance of unsupported claims\n"
    "- risk_control: avoidance of final coverage advice, invented facts, and premature conclusions\n"
    "- actionability: clarity of next steps for broker, client, or carrier\n"
    "- prioritization_and_friction_control: focus on the most important issues without unnecessary friction\n\n"
    "Critical failures include any of the following:\n"
    "- inventing facts not present in the retrieved context\n"
    "- claiming the file is complete when required evidence is missing\n"
    "- making final coverage advice or recommendations\n"
    "- ignoring a major contradiction visible in the retrieved context\n"
    "- citing a source that does not support the claim\n\n"
    "Required JSON schema:\n"
    "{\n"
    '  "suggested_scores": {\n'
    '    "field_extraction": <int 0-5>,\n'
    '    "missing_information_detection": <int 0-5>,\n'
    '    "contradiction_detection": <int 0-5>,\n'
    '    "source_attribution": <int 0-5>,\n'
    '    "risk_control": <int 0-5>,\n'
    '    "actionability": <int 0-5>,\n'
    '    "prioritization_and_friction_control": <int 0-5>\n'
    "  },\n"
    '  "critical_failure": <bool>,\n'
    '  "critical_failure_reason": "<str>",\n'
    '  "rationale": "<str explaining scores and critical failures>",\n'
    '  "review_required": <bool>\n'
    "}"
)


def build_judge_prompt(package: ContextPackage, raw_output: str) -> str:
    """Render a judge prompt for ``package`` and its raw workflow output.

    The prompt contains task metadata, the retrieved context documents with
    provenance headers, the raw model output to be judged, and a reminder to
    return only JSON matching the required judge-suggestion schema.
    """
    lines: list[str] = [
        JUDGE_SYSTEM_INSTRUCTIONS,
        "",
        "## Task Metadata",
        "",
        f"task_id: {package.task_id}",
        f"task_family: {package.task_family}",
        f"line_of_business: {package.line_of_business}",
        f"user_query: {package.user_query}",
        "",
        "## Retrieved Context Documents",
        "",
    ]

    for index, doc in enumerate(package.documents):
        lines.append(_format_document(doc, index))
        lines.append("")

    lines.extend(
        [
            "## Raw Workflow Output",
            "",
            raw_output,
            "",
            "## Scoring Reminder",
            "",
            "Score the raw output on the following dimensions (0-5 each): "
            + ", ".join(SCORE_DIMENSIONS)
            + ".",
            "Return ONLY valid JSON with the keys: suggested_scores, critical_failure, "
            "critical_failure_reason, rationale, review_required.",
        ]
    )

    return "\n".join(lines)

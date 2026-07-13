from broker_retrieval_bench.workflow.models import (
    ContextDocument,
    ContextLimits,
    ContextPackage,
)
from broker_retrieval_bench.workflow.prompts import EVAL_SYSTEM_INSTRUCTIONS, build_eval_prompt


def _make_package() -> ContextPackage:
    return ContextPackage(
        task_id="task_eo_submission_novasys_2026",
        user_query="Prepare the 2026 E&O renewal context.",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        documents=[
            ContextDocument(
                document_id="doc_policy_novasys_2026_current",
                rank=1,
                retrieval_score=-2.31,
                gold_label="required",
                source_system="drive",
                document_type="policy",
                path="synthetic_workspace/drive/clients/novasys/policies/eo_policy_2026_current.pdf",
                is_current_version=True,
                text="Policy text here.",
            ),
            ContextDocument(
                document_id="doc_email_novasys_followup",
                rank=2,
                retrieval_score=-3.14,
                gold_label="supporting",
                source_system="gmail",
                document_type="email_thread",
                path="synthetic_workspace/gmail/threads/novasys_followup.eml",
                is_current_version=False,
                text="Email body here.",
            ),
        ],
        context_limits=ContextLimits(
            max_chars=60000,
            truncated=False,
            included_documents=2,
            dropped_documents=0,
        ),
    )


def test_eval_system_instructions_is_non_empty_string() -> None:
    assert isinstance(EVAL_SYSTEM_INSTRUCTIONS, str)
    assert "broker" in EVAL_SYSTEM_INSTRUCTIONS.lower()


def test_build_eval_prompt_includes_user_query() -> None:
    package = _make_package()
    prompt = build_eval_prompt(package)
    assert package.user_query in prompt


def test_build_eval_prompt_includes_document_provenance() -> None:
    package = _make_package()
    prompt = build_eval_prompt(package)

    doc = package.documents[0]
    assert f"document_id: {doc.document_id}" in prompt
    assert f"rank: {doc.rank}" in prompt
    assert f"source_system: {doc.source_system}" in prompt
    assert f"document_type: {doc.document_type}" in prompt
    assert f"path: {doc.path}" in prompt
    assert f"is_current_version: {doc.is_current_version}" in prompt


def test_build_eval_prompt_includes_document_text() -> None:
    package = _make_package()
    prompt = build_eval_prompt(package)

    for doc in package.documents:
        assert doc.text in prompt


def test_build_eval_prompt_includes_second_document() -> None:
    package = _make_package()
    prompt = build_eval_prompt(package)

    second = package.documents[1]
    assert f"document_id: {second.document_id}" in prompt
    assert f"rank: {second.rank}" in prompt
    assert second.text in prompt


def test_build_eval_prompt_is_deterministic() -> None:
    package = _make_package()
    assert build_eval_prompt(package) == build_eval_prompt(package)

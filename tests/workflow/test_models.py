import pytest

from broker_retrieval_bench.workflow.models import (
    SCORE_DIMENSIONS,
    ContextDocument,
    ContextLimits,
    ContextPackage,
    JudgeSuggestion,
    RetrievedDoc,
    RetrievalRunRecord,
)


def test_score_dimensions_has_seven_entries() -> None:
    assert len(SCORE_DIMENSIONS) == 7
    assert "field_extraction" in SCORE_DIMENSIONS


def test_retrieved_doc_construction() -> None:
    doc = RetrievedDoc(
        rank=1,
        document_id="doc_1",
        score=0.9,
        label="required",
        path="synthetic_workspace/drive/doc.md",
        source_system="drive",
        document_type="policy",
    )
    assert doc.document_id == "doc_1"
    assert doc.is_current_version is True


def test_retrieval_run_record_construction() -> None:
    record = RetrievalRunRecord(
        task_id="task_1",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        query="Prepare renewal context",
        top_k=10,
        retrieved_documents=[
            RetrievedDoc(
                rank=1,
                document_id="doc_1",
                score=0.9,
                path="synthetic_workspace/drive/doc.md",
                source_system="drive",
                document_type="policy",
            )
        ],
    )
    assert record.task_id == "task_1"
    assert len(record.retrieved_documents) == 1


def test_context_document_construction() -> None:
    doc = ContextDocument(
        document_id="doc_1",
        rank=1,
        retrieval_score=0.9,
        gold_label="required",
        source_system="drive",
        document_type="policy",
        path="synthetic_workspace/drive/doc.md",
        text="Policy text",
    )
    assert doc.text == "Policy text"


def test_context_package_construction() -> None:
    package = ContextPackage(
        task_id="task_1",
        user_query="Prepare renewal context",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        documents=[
            ContextDocument(
                document_id="doc_1",
                rank=1,
                retrieval_score=0.9,
                source_system="drive",
                document_type="policy",
                path="synthetic_workspace/drive/doc.md",
                text="Policy text",
            )
        ],
        context_limits=ContextLimits(
            max_chars=60000,
            truncated=False,
            included_documents=1,
            dropped_documents=0,
        ),
    )
    assert package.context_limits.included_documents == 1


def test_judge_suggestion_valid_scores() -> None:
    scores = {dim: 3 for dim in SCORE_DIMENSIONS}
    suggestion = JudgeSuggestion(
        task_id="task_1",
        suggested_scores=scores,
        critical_failure=False,
        rationale="Looks reasonable.",
    )
    assert suggestion.suggested_scores["field_extraction"] == 3
    assert suggestion.review_required is True


def test_judge_suggestion_rejects_out_of_range_scores() -> None:
    scores = {dim: 3 for dim in SCORE_DIMENSIONS}
    scores["field_extraction"] = 6
    with pytest.raises(ValueError) as exc:
        JudgeSuggestion(
            task_id="task_1",
            suggested_scores=scores,
            critical_failure=False,
        )
    assert "field_extraction" in str(exc.value)
    assert "between 0 and 5" in str(exc.value)


def test_judge_suggestion_rejects_negative_scores() -> None:
    scores = {dim: 3 for dim in SCORE_DIMENSIONS}
    scores["risk_control"] = -1
    with pytest.raises(ValueError) as exc:
        JudgeSuggestion(
            task_id="task_1",
            suggested_scores=scores,
            critical_failure=False,
        )
    assert "risk_control" in str(exc.value)


def test_judge_suggestion_requires_all_dimensions() -> None:
    scores = {dim: 3 for dim in SCORE_DIMENSIONS[:-1]}
    with pytest.raises(ValueError) as exc:
        JudgeSuggestion(
            task_id="task_1",
            suggested_scores=scores,
            critical_failure=False,
        )
    assert "missing score dimension" in str(exc.value)


def test_judge_suggestion_rejects_unknown_dimension() -> None:
    scores = {dim: 3 for dim in SCORE_DIMENSIONS}
    scores["unknown_dimension"] = 3
    with pytest.raises(ValueError) as exc:
        JudgeSuggestion(
            task_id="task_1",
            suggested_scores=scores,
            critical_failure=False,
        )
    assert "unknown score dimension" in str(exc.value)


def test_model_dump_round_trips() -> None:
    doc = RetrievedDoc(
        rank=1,
        document_id="doc_1",
        score=0.9,
        path="synthetic_workspace/drive/doc.md",
        source_system="drive",
        document_type="policy",
    )
    data = doc.model_dump()
    restored = RetrievedDoc.model_validate(data)
    assert restored.document_id == doc.document_id

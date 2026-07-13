from pathlib import Path

import pytest
import yaml

from broker_retrieval_bench.workflow.context import ContextBuildError, build_context_packages
from broker_retrieval_bench.workflow.models import (
    ContextDocument,
    ContextPackage,
    DroppedDocumentRef,
    RetrievedDoc,
    RetrievalRunRecord,
)


def _make_record(
    task_id: str,
    docs: list[tuple[int, str, str, str]],
) -> RetrievalRunRecord:
    """Build a retrieval record from compact doc tuples (rank, doc_id, path, text ignored)."""
    return RetrievalRunRecord(
        task_id=task_id,
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        query="Prepare renewal context",
        top_k=10,
        retrieved_documents=[
            RetrievedDoc(
                rank=rank,
                document_id=doc_id,
                score=1.0 / rank,
                label="required",
                path=path,
                source_system="drive",
                document_type="policy",
                is_current_version=True,
            )
            for rank, doc_id, path, _ in docs
        ],
    )


def _write_workspace_docs(workspace_dir: Path, docs: list[tuple[str, str]]) -> None:
    """Write document files into the workspace directory."""
    for rel_path, text in docs:
        doc_path = workspace_dir / rel_path
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(text, encoding="utf-8")


def test_happy_path_two_docs_fit(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    _write_workspace_docs(
        workspace_dir,
        [("a.md", "Alpha document text."), ("b.md", "Beta document text.")],
    )

    record = _make_record(
        "t1",
        [(1, "d1", "a.md", ""), (2, "d2", "b.md", "")],
    )

    packages = build_context_packages(
        [record],
        workspace_dir=workspace_dir,
        max_context_chars=1000,
    )

    assert len(packages) == 1
    package = packages[0]
    assert isinstance(package, ContextPackage)
    assert package.task_id == "t1"
    assert len(package.documents) == 2
    assert all(isinstance(d, ContextDocument) for d in package.documents)
    assert package.documents[0].document_id == "d1"
    assert package.documents[1].document_id == "d2"
    assert package.documents[0].gold_label == "required"
    assert package.documents[0].path == "a.md"
    assert "Alpha" in package.documents[0].text
    assert package.context_limits.truncated is False
    assert package.context_limits.included_documents == 2
    assert package.context_limits.dropped_documents == 0


def test_budget_truncation_stops_at_document_boundary(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    _write_workspace_docs(
        workspace_dir,
        [("a.md", "aaa"), ("b.md", "bbb")],
    )

    record = _make_record(
        "t1",
        [(1, "d1", "a.md", ""), (2, "d2", "b.md", "")],
    )

    packages = build_context_packages(
        [record],
        workspace_dir=workspace_dir,
        max_context_chars=3,
    )

    package = packages[0]
    assert len(package.documents) == 1
    assert package.documents[0].document_id == "d1"
    assert package.context_limits.truncated is True
    assert package.context_limits.included_documents == 1
    assert package.context_limits.dropped_documents == 1


def test_top_k_caps_considered_documents(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    _write_workspace_docs(
        workspace_dir,
        [("a.md", "a"), ("b.md", "b"), ("c.md", "c")],
    )

    record = _make_record(
        "t1",
        [
            (1, "d1", "a.md", ""),
            (2, "d2", "b.md", ""),
            (3, "d3", "c.md", ""),
        ],
    )

    packages = build_context_packages(
        [record],
        workspace_dir=workspace_dir,
        max_context_chars=1000,
        top_k=2,
    )

    package = packages[0]
    assert len(package.documents) == 2
    assert [d.document_id for d in package.documents] == ["d1", "d2"]
    assert package.context_limits.included_documents == 2
    assert package.context_limits.dropped_documents == 0


def test_max_tasks_caps_processed_records(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    for name in ("a.md", "b.md", "c.md"):
        (workspace_dir / name).write_text("text", encoding="utf-8")

    records = [
        _make_record("t1", [(1, "d1", "a.md", "")]),
        _make_record("t2", [(1, "d2", "b.md", "")]),
        _make_record("t3", [(1, "d3", "c.md", "")]),
    ]

    packages = build_context_packages(
        records,
        workspace_dir=workspace_dir,
        max_context_chars=1000,
        max_tasks=2,
    )

    assert len(packages) == 2
    assert [p.task_id for p in packages] == ["t1", "t2"]


def test_missing_file_raises_context_build_error(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    record = _make_record("t1", [(1, "d1", "missing.md", "")])

    with pytest.raises(ContextBuildError) as exc:
        build_context_packages([record], workspace_dir=workspace_dir)

    message = str(exc.value)
    assert "t1" in message
    assert "d1" in message
    assert "missing.md" in message


def test_empty_context_raises_context_build_error(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    _write_workspace_docs(workspace_dir, [("a.md", "too long text")])
    record = _make_record("t1", [(1, "d1", "a.md", "")])

    with pytest.raises(ContextBuildError) as exc:
        build_context_packages(
            [record],
            workspace_dir=workspace_dir,
            max_context_chars=5,
        )

    assert "t1" in str(exc.value)
    assert "empty context" in str(exc.value)


def test_absolute_path_resolution(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    doc_path = tmp_path / "external.md"
    doc_path.write_text("external text", encoding="utf-8")

    record = _make_record("t1", [(1, "d1", str(doc_path), "")])

    packages = build_context_packages(
        [record],
        workspace_dir=workspace_dir,
        max_context_chars=1000,
    )

    assert len(packages[0].documents) == 1
    assert packages[0].documents[0].text == "external text"
    assert packages[0].documents[0].path == str(doc_path)


def test_relative_path_resolved_against_workspace_dir(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    subdir = workspace_dir / "docs"
    subdir.mkdir()
    (subdir / "nested.md").write_text("nested text", encoding="utf-8")

    record = _make_record("t1", [(1, "d1", "docs/nested.md", "")])

    packages = build_context_packages(
        [record],
        workspace_dir=workspace_dir,
        max_context_chars=1000,
    )

    assert len(packages[0].documents) == 1
    assert packages[0].documents[0].text == "nested text"


def _write_manifest(tmp_path: Path, document_ids: list[str]) -> Path:
    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump({"documents": [{"document_id": doc_id} for doc_id in document_ids]}),
        encoding="utf-8",
    )
    return manifest_path


def test_build_context_packages_validates_manifest_ids(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    _write_workspace_docs(workspace_dir, [("a.md", "alpha")])

    manifest_path = _write_manifest(tmp_path, ["d1"])
    record = _make_record("t1", [(1, "d1", "a.md", "")])

    packages = build_context_packages(
        [record],
        workspace_dir=workspace_dir,
        max_context_chars=1000,
        manifest_path=manifest_path,
    )

    assert len(packages) == 1
    assert packages[0].task_id == "t1"


def test_build_context_packages_manifest_missing_id(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    _write_workspace_docs(workspace_dir, [("a.md", "alpha")])

    manifest_path = _write_manifest(tmp_path, ["other_id"])
    record = _make_record("t1", [(1, "d1", "a.md", "")])

    with pytest.raises(ContextBuildError) as exc:
        build_context_packages(
            [record],
            workspace_dir=workspace_dir,
            max_context_chars=1000,
            manifest_path=manifest_path,
        )

    message = str(exc.value)
    assert "d1" in message
    assert "t1" in message
    assert str(manifest_path) in message


def test_build_context_packages_manifest_file_missing(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    _write_workspace_docs(workspace_dir, [("a.md", "alpha")])

    manifest_path = tmp_path / "does_not_exist.yaml"
    record = _make_record("t1", [(1, "d1", "a.md", "")])

    with pytest.raises(ContextBuildError) as exc:
        build_context_packages(
            [record],
            workspace_dir=workspace_dir,
            max_context_chars=1000,
            manifest_path=manifest_path,
        )

    assert "manifest file not found" in str(exc.value)


def test_dropped_documents_carry_provenance(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    _write_workspace_docs(
        workspace_dir,
        [("a.md", "aaa"), ("b.md", "bbb"), ("c.md", "ccc")],
    )

    record = RetrievalRunRecord(
        task_id="t1",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        query="Prepare renewal context",
        top_k=10,
        retrieved_documents=[
            RetrievedDoc(
                rank=1,
                document_id="d1",
                score=1.0,
                label="required",
                path="a.md",
                source_system="drive",
                document_type="policy",
                is_current_version=True,
            ),
            RetrievedDoc(
                rank=2,
                document_id="d2",
                score=0.5,
                label="supporting",
                path="b.md",
                source_system="drive",
                document_type="loss_run",
                is_current_version=True,
            ),
            RetrievedDoc(
                rank=3,
                document_id="d3",
                score=0.1,
                label="forbidden",
                path="c.md",
                source_system="drive",
                document_type="email",
                is_current_version=False,
            ),
        ],
    )

    packages = build_context_packages(
        [record],
        workspace_dir=workspace_dir,
        max_context_chars=3,
    )

    package = packages[0]
    assert len(package.documents) == 1
    assert package.documents[0].document_id == "d1"
    assert package.context_limits.dropped_documents == 2
    assert len(package.dropped_document_refs) == 2

    dropped_by_id = {ref.document_id: ref for ref in package.dropped_document_refs}
    assert "d2" in dropped_by_id
    assert "d3" in dropped_by_id

    d2 = dropped_by_id["d2"]
    assert isinstance(d2, DroppedDocumentRef)
    assert d2.rank == 2
    assert d2.retrieval_score == 0.5
    assert d2.gold_label == "supporting"
    assert d2.source_system == "drive"
    assert d2.document_type == "loss_run"
    assert d2.path == "b.md"
    assert d2.is_current_version is True
    assert not hasattr(d2, "text")

    d3 = dropped_by_id["d3"]
    assert d3.rank == 3
    assert d3.gold_label == "forbidden"
    assert d3.is_current_version is False

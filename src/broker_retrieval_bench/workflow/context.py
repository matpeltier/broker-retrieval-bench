"""Build context packages from a Spec 3 retrieval run."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from broker_retrieval_bench.extraction.text import ExtractionError, extract_text
from broker_retrieval_bench.workflow.models import (
    ContextDocument,
    ContextLimits,
    ContextPackage,
    DroppedDocumentRef,
    RetrievalRunRecord,
)


class ContextBuildError(Exception):
    """Raised when context packages cannot be built for a retrieval run."""


def _resolve_document_path(doc_path: str, workspace_dir: Path) -> Path:
    """Resolve a document path against the workspace directory if relative."""
    resolved = Path(doc_path)
    if not resolved.is_absolute():
        resolved = workspace_dir / resolved
    return resolved


def _load_manifest_document_ids(manifest_path: Path) -> set[str]:
    """Load the set of valid document_ids from a workspace manifest YAML."""
    if not manifest_path.exists():
        raise ContextBuildError(f"manifest file not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict) or "documents" not in data or not data["documents"]:
        raise ContextBuildError(f"manifest {manifest_path} contains no documents")

    document_ids: set[str] = set()
    for entry in data["documents"]:
        if not isinstance(entry, dict):
            raise ContextBuildError(
                f"manifest {manifest_path} contains invalid document entry: {entry!r}"
            )
        document_id = entry.get("document_id")
        if document_id is None:
            raise ContextBuildError(
                f"manifest {manifest_path} contains document entry without document_id"
            )
        document_ids.add(document_id)

    return document_ids


def _extract_document_text(
    resolved_path: Path,
    task_id: str,
    document_id: str,
) -> str:
    """Extract text from a resolved document path, wrapping errors."""
    try:
        return extract_text(resolved_path)
    except ExtractionError as exc:
        raise ContextBuildError(
            f"could not extract text for task {task_id}, document {document_id} "
            f"at {resolved_path}: {exc}"
        ) from exc


def _select_documents(
    record: RetrievalRunRecord,
    workspace_dir: Path,
    max_context_chars: int,
    top_k: int | None,
) -> tuple[list[ContextDocument], ContextLimits, list[DroppedDocumentRef]]:
    """Select documents for a single task respecting rank order and char budget."""
    sorted_docs = sorted(record.retrieved_documents, key=lambda doc: doc.rank)
    if top_k is not None:
        sorted_docs = sorted_docs[: max(top_k, 0)]

    context_docs: list[ContextDocument] = []
    used_chars = 0

    for doc in sorted_docs:
        resolved_path = _resolve_document_path(doc.path, workspace_dir)

        if not resolved_path.exists():
            raise ContextBuildError(
                f"missing document for task {record.task_id}, document {doc.document_id}: "
                f"{resolved_path}"
            )

        text = _extract_document_text(resolved_path, record.task_id, doc.document_id)

        if used_chars + len(text) > max_context_chars:
            break

        context_docs.append(
            ContextDocument(
                document_id=doc.document_id,
                rank=doc.rank,
                retrieval_score=doc.score,
                gold_label=doc.label,
                source_system=doc.source_system,
                document_type=doc.document_type,
                path=doc.path,
                is_current_version=doc.is_current_version,
                text=text,
            )
        )
        used_chars += len(text)

    included = len(context_docs)
    dropped = len(sorted_docs) - included

    if included == 0:
        raise ContextBuildError(
            f"empty context for task {record.task_id}: no documents fit within "
            f"max_context_chars={max_context_chars}"
        )

    dropped_refs = [
        DroppedDocumentRef(
            document_id=doc.document_id,
            rank=doc.rank,
            retrieval_score=doc.score,
            gold_label=doc.label,
            source_system=doc.source_system,
            document_type=doc.document_type,
            path=doc.path,
            is_current_version=doc.is_current_version,
        )
        for doc in sorted_docs[included:]
    ]

    return (
        context_docs,
        ContextLimits(
            max_chars=max_context_chars,
            truncated=dropped > 0,
            included_documents=included,
            dropped_documents=dropped,
        ),
        dropped_refs,
    )


def _build_single_package(
    record: RetrievalRunRecord,
    workspace_dir: Path,
    max_context_chars: int,
    top_k: int | None,
) -> ContextPackage:
    """Build a ``ContextPackage`` for a single retrieval record."""
    documents, limits, dropped_refs = _select_documents(
        record, workspace_dir, max_context_chars, top_k
    )

    return ContextPackage(
        task_id=record.task_id,
        user_query=record.query,
        task_family=record.task_family,
        line_of_business=record.line_of_business,
        documents=documents,
        context_limits=limits,
        dropped_document_refs=dropped_refs,
    )


def build_context_packages(
    records: list[RetrievalRunRecord],
    *,
    workspace_dir: str | os.PathLike,
    max_context_chars: int = 60000,
    top_k: int | None = None,
    max_tasks: int | None = None,
    manifest_path: str | os.PathLike | None = None,
) -> list[ContextPackage]:
    """Build a ``ContextPackage`` for each retrieval record.

    Args:
        records: Retrieval run records in desired order.
        workspace_dir: Base directory used to resolve relative document paths.
        max_context_chars: Per-task character budget for extracted document text.
        top_k: If provided, only consider the first ``top_k`` retrieved documents
            (by ascending rank) for each task.
        max_tasks: If provided, only process the first ``max_tasks`` records.
        manifest_path: If provided, validate that every referenced document_id
            exists in the workspace manifest before building each package.

    Raises:
        ContextBuildError: If a referenced document is missing, text extraction
            fails, no documents can be included for a task, or a referenced
            document_id is not present in the manifest at ``manifest_path``.

    Returns:
        A list of ``ContextPackage`` objects in the same order as ``records``
        (subject to ``max_tasks``).
    """
    workspace_dir = Path(workspace_dir)

    if max_tasks is not None:
        records = records[: max(max_tasks, 0)]

    valid_ids: set[str] | None = None
    if manifest_path is not None:
        valid_ids = _load_manifest_document_ids(Path(manifest_path))

    packages: list[ContextPackage] = []
    for record in records:
        if valid_ids is not None:
            for doc in record.retrieved_documents:
                if doc.document_id not in valid_ids:
                    raise ContextBuildError(
                        f"document_id '{doc.document_id}' (task {record.task_id}) "
                        f"not found in manifest {manifest_path}"
                    )

        packages.append(
            _build_single_package(record, workspace_dir, max_context_chars, top_k)
        )

    return packages

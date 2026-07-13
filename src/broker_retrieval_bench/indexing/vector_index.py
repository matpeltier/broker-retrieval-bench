"""Build a FAISS vector index from a workspace manifest."""
from __future__ import annotations

import asyncio
import json
import shutil
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
import yaml

from broker_retrieval_bench.indexing.manifest_loader import ManifestData
from broker_retrieval_bench.indexing.text_extract import TextExtractionError, extract_text


class VectorIndexError(Exception):
    """Raised when a document cannot be embedded or the FAISS index cannot be built."""


def build_vector_index(
    manifest: ManifestData,
    dest_dir: Path,
    workspace_root: Path,
    *,
    embedding_client,
    embedding_model: str,
    force: bool = False,
) -> Path:
    """Embed every document and persist a FAISS inner-product index.

    Vectors are L2-normalized so that ``IndexFlatIP`` computes cosine
    similarity. The caller is responsible for providing an async embedding
    client; the async work is bridged with ``asyncio.run`` because the
    indexing CLI is synchronous.
    """
    if dest_dir.exists() and not force:
        raise FileExistsError(f"Index already exists: {dest_dir}. Use --force to rebuild.")
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    texts: list[str] = []
    for doc in manifest.documents:
        file_path = workspace_root / doc.path
        if not file_path.exists():
            raise FileNotFoundError(f"Document path does not exist: {doc.path}")

        try:
            body = extract_text(file_path, doc.format)
        except TextExtractionError as exc:
            raise VectorIndexError(f"Failed to extract text for {doc.document_id}: {exc}") from exc

        name = file_path.name
        text = (
            f"Title: {name}\n"
            f"Source: {doc.source_system}\n"
            f"Document Type: {doc.document_type}\n"
            f"Line of Business: {doc.line_of_business or ''}\n"
            f"Summary: {doc.content_summary}\n"
            f"{body}"
        )
        texts.append(text)

    vectors = asyncio.run(embedding_client.embed_texts(texts))

    if len(vectors) != len(manifest.documents):
        raise VectorIndexError(
            f"Embedding length mismatch: expected {len(manifest.documents)}, got {len(vectors)}"
        )
    if not vectors:
        raise VectorIndexError("No document vectors were produced.")

    dim = len(vectors[0])
    for vector in vectors:
        if len(vector) != dim:
            raise VectorIndexError(
                f"Inconsistent embedding dimensions: expected {dim}, got {len(vector)}"
            )

    arr = np.array(vectors, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr /= norms

    index = faiss.IndexFlatIP(dim)
    index.add(arr)

    faiss.write_index(index, str(dest_dir / "documents.faiss"))
    np.save(dest_dir / "embeddings.npy", arr)

    document_ids = [doc.document_id for doc in manifest.documents]
    (dest_dir / "document_ids.json").write_text(json.dumps(document_ids, indent=2))

    metadata = {
        "embedding_model": embedding_model,
        "dimensions": dim,
        "normalized": True,
        "similarity_metric": "inner_product",
        "count": len(manifest.documents),
    }
    (dest_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    config = {
        "embedding_model": embedding_model,
        "dimensions": dim,
        "normalized": True,
        "similarity_metric": "inner_product",
        "timestamp": datetime.now().isoformat(),
    }
    (dest_dir / "config.yaml").write_text(yaml.safe_dump(config))

    return dest_dir

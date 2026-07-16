"""BM25 retriever backed by SQLite FTS5."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from broker_retrieval_bench.indexing.manifest_loader import ManifestData
from broker_retrieval_bench.retrieval.models import MetadataFilters, RetrievedDocument


def _sanitize_query(query: str) -> str:
    """Tokenize a raw query into safe FTS5 tokens joined by OR.

    FTS5 implicit-AND on long natural-language queries returns zero matches
    (no document contains every token), so we join with OR and let BM25
    ranking reward documents containing more of the query terms.
    """
    tokens = [token for token in re.findall(r"[a-zA-Z0-9]+", query) if token]
    return " OR ".join(tokens)


class BM25Retriever:
    strategy: str = "bm25"

    def __init__(self, index_root: Path, manifest: ManifestData):
        self.index_root = Path(index_root)
        self.manifest = manifest
        self.db_path = self.index_root
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite index not found: {self.db_path}")

    def retrieve(self, query: str, filters: MetadataFilters, top_k: int) -> list[RetrievedDocument]:
        candidate_ids = self._candidate_ids(filters)
        if not candidate_ids:
            return []
        match_query = _sanitize_query(query)
        if not match_query:
            return []
        placeholders = ",".join("?" * len(candidate_ids))
        sql = f"""
            SELECT d.document_id, d.path, d.source_system, d.document_type, d.line_of_business,
                   d.is_current_version, d.noise_tags, rank
            FROM document_fts f
            JOIN documents d ON d.document_id = f.document_id
            WHERE f.document_fts MATCH ? AND d.document_id IN ({placeholders})
            ORDER BY rank
            LIMIT ?
        """
        params = (match_query, *candidate_ids, top_k)
        with sqlite3.connect(str(self.db_path)) as conn:
            rows = conn.execute(sql, params).fetchall()
        results: list[RetrievedDocument] = []
        for rank, row in enumerate(rows, start=1):
            doc_id, path, source_system, document_type, lob, is_current, noise_tags, score = row
            results.append(
                RetrievedDocument(
                    document_id=doc_id,
                    rank=rank,
                    score=float(score),
                    path=path,
                    source_system=source_system,
                    document_type=document_type,
                    line_of_business=lob,
                    is_current_version=bool(is_current),
                    noise_tags=noise_tags.split(",") if noise_tags else [],
                    bm25_rank=rank,
                    bm25_score=float(score),
                )
            )
        return results

    def _candidate_ids(self, filters: MetadataFilters) -> list[str]:
        clauses: list[str] = []
        params: list[str | None] = []
        if filters.client_id:
            clauses.append("client_id = ?")
            params.append(filters.client_id)
        if filters.account_id:
            clauses.append("account_id = ?")
            params.append(filters.account_id)
        if filters.line_of_business:
            clauses.append("(line_of_business = ? OR line_of_business IS NULL)")
            params.append(filters.line_of_business)
        where = " AND ".join(clauses) if clauses else "1=1"
        sql = f"SELECT document_id FROM documents WHERE {where}"
        with sqlite3.connect(str(self.db_path)) as conn:
            return [row[0] for row in conn.execute(sql, params).fetchall()]

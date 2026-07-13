"""Build and query the SQLite FTS5 document index."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from broker_retrieval_bench.indexing.manifest_loader import DocumentRecord, ManifestData
from broker_retrieval_bench.indexing.text_extract import TextExtractionError, extract_text


class Fts5UnavailableError(Exception):
    """Raised when SQLite is compiled without FTS5."""


class SqliteIndex:
    def __init__(self, db_path: Path):
        self.db_path = db_path

    def check_fts5(self) -> None:
        with sqlite3.connect(":memory:") as conn:
            options = [row[0] for row in conn.execute("PRAGMA compile_options").fetchall()]
        if not any("FTS5" in opt for opt in options):
            raise Fts5UnavailableError(
                "SQLite is compiled without FTS5. Install a Python build with FTS5 enabled."
            )


def build_index(manifest: ManifestData, dest: Path, workspace_root: Path, force: bool = False) -> Path:
    if dest.exists() and not force:
        raise FileExistsError(f"Index already exists: {dest}. Use --force to rebuild.")
    if dest.exists():
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)

    index = SqliteIndex(dest)
    index.check_fts5()

    conn = sqlite3.connect(str(dest))
    try:
        _create_schema(conn)
        for doc in manifest.documents:
            file_path = workspace_root / doc.path
            if not file_path.exists():
                raise FileNotFoundError(f"Document path does not exist: {doc.path}")
            try:
                body = extract_text(file_path, doc.format)
            except TextExtractionError:
                raise
            title = file_path.name
            _insert_document(conn, doc, title, body)
        conn.commit()
    finally:
        conn.close()
    return dest


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS documents")
    conn.execute("DROP TABLE IF EXISTS document_fts")
    conn.execute(
        """
        CREATE TABLE documents (
          document_id TEXT PRIMARY KEY,
          path TEXT NOT NULL,
          source_system TEXT NOT NULL,
          format TEXT NOT NULL,
          document_type TEXT NOT NULL,
          client_id TEXT,
          account_id TEXT,
          carrier_id TEXT,
          policy_id TEXT,
          line_of_business TEXT,
          created_at TEXT,
          effective_date TEXT,
          expiry_date TEXT,
          version_id TEXT,
          is_current_version INTEGER NOT NULL,
          is_duplicate_of TEXT,
          is_distractor INTEGER NOT NULL,
          noise_tags TEXT,
          content_summary TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE document_fts USING fts5(
          document_id UNINDEXED,
          title,
          body,
          tokenize='porter unicode61'
        )
        """
    )


def _insert_document(conn: sqlite3.Connection, doc: DocumentRecord, title: str, body: str) -> None:
    conn.execute(
        """
        INSERT INTO documents (
          document_id, path, source_system, format, document_type, client_id, account_id,
          carrier_id, policy_id, line_of_business, created_at, effective_date, expiry_date,
          version_id, is_current_version, is_duplicate_of, is_distractor, noise_tags, content_summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            doc.document_id,
            doc.path,
            doc.source_system,
            doc.format,
            doc.document_type,
            doc.client_id,
            doc.account_id,
            doc.carrier_id,
            doc.policy_id,
            doc.line_of_business,
            doc.created_at,
            doc.effective_date,
            doc.expiry_date,
            doc.version_id,
            int(doc.is_current_version),
            doc.is_duplicate_of,
            int(doc.is_distractor),
            ",".join(doc.noise_tags),
            doc.content_summary,
        ),
    )
    conn.execute(
        "INSERT INTO document_fts (document_id, title, body) VALUES (?, ?, ?)",
        (doc.document_id, title, body),
    )

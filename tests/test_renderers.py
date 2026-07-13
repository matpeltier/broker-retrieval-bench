from pathlib import Path

from broker_retrieval_bench.models import Document, DocumentFormat, DocumentType, SourceSystem
from broker_retrieval_bench.rendering import text as textrender


def _doc(fmt, dtype, **kw):
    return Document(document_id="d", source_system=SourceSystem.CRM,
                    path="x", format=fmt, document_type=dtype, client_id="c", **kw)


def test_write_markdown(tmp_path):
    d = _doc(DocumentFormat.MD, DocumentType.NOTE, text="# hi\nbody")
    p = tmp_path / "n.md"
    textrender.write_text(p, d)
    assert p.read_text() == "# hi\nbody"


def test_write_json(tmp_path):
    d = _doc(DocumentFormat.JSON, DocumentType.CRM_RECORD, payload={"a": 1})
    p = tmp_path / "r.json"
    textrender.write_json(p, d)
    import json
    assert json.loads(p.read_text()) == {"a": 1}


def test_write_yaml(tmp_path):
    d = _doc(DocumentFormat.YAML, DocumentType.CRM_RECORD, payload={"a": 1})
    p = tmp_path / "r.yaml"
    textrender.write_yaml(p, d)
    assert "a: 1" in p.read_text()

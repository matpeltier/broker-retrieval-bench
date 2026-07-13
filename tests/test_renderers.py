from pathlib import Path

from broker_retrieval_bench.models import Document, DocumentFormat, DocumentType, SourceSystem
from broker_retrieval_bench.rendering import text as textrender
from broker_retrieval_bench.rendering import render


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


def _assert_pdf_openable(p):
    assert p.read_bytes()[:4] == b"%PDF"


def test_render_pdf(tmp_path):
    d = _doc(DocumentFormat.PDF, DocumentType.POLICY,
             text="Policy schedule for Acme Ltd. Limits 1M/2M.")
    p = tmp_path / "pol.pdf"
    render(p, d)
    assert p.exists() and p.stat().st_size > 0
    _assert_pdf_openable(p)


def test_render_docx(tmp_path):
    d = _doc(DocumentFormat.DOCX, DocumentType.QUESTIONNAIRE, text="Renewal questionnaire answers.")
    p = tmp_path / "q.docx"
    render(p, d)
    import docx
    opened = docx.Document(str(p))
    assert opened.paragraphs[0].text.startswith("Renewal")


def test_render_xlsx(tmp_path):
    d = _doc(DocumentFormat.XLSX, DocumentType.CRM_EXPORT,
             payload={"rows": [{"client": "Acme", "revenue": 5}, {"client": "Beta", "revenue": 3}]})
    p = tmp_path / "e.xlsx"
    render(p, d)
    from openpyxl import load_workbook
    wb = load_workbook(p)
    assert wb.active.max_row >= 3


def test_render_csv(tmp_path):
    d = _doc(DocumentFormat.CSV, DocumentType.CRM_EXPORT,
             payload={"rows": [{"client": "Acme", "revenue": 5}]})
    p = tmp_path / "e.csv"
    render(p, d)
    assert "client,revenue" in p.read_text()


def test_crm_docs_render_populated(tmp_path, base_env):
    from broker_retrieval_bench.config import Config
    from broker_retrieval_bench.generation.entities import EntityFactory
    from broker_retrieval_bench.generation.noise import NoisePlanner
    from broker_retrieval_bench.models import DocumentType
    from broker_retrieval_bench.rendering import render
    from openpyxl import load_workbook

    cfg = Config.from_env({**base_env, "NB_CUSTOMERS": "3"})
    ws = NoisePlanner.plan(EntityFactory.create(cfg))
    crm_rec = next(d for d in ws.documents if d.document_type == DocumentType.CRM_RECORD)
    # CRM_EXPORT format is a 50/50 xlsx/csv coin-flip per account (noise.py), so select
    # one of each format deterministically instead of grabbing the first doc (which may
    # be a .csv and would then fail openpyxl.load_workbook).
    crm_exp_xlsx = next(
        (d for d in ws.documents
         if d.document_type == DocumentType.CRM_EXPORT and d.format == DocumentFormat.XLSX),
        None,
    )
    crm_exp_csv = next(
        (d for d in ws.documents
         if d.document_type == DocumentType.CRM_EXPORT and d.format == DocumentFormat.CSV),
        None,
    )
    assert crm_exp_xlsx is not None, "expected at least one XLSX CRM_EXPORT"
    assert crm_exp_csv is not None, "expected at least one CSV CRM_EXPORT"

    render(tmp_path / crm_rec.path, crm_rec)
    render(tmp_path / crm_exp_xlsx.path, crm_exp_xlsx)
    render(tmp_path / crm_exp_csv.path, crm_exp_csv)

    yaml_text = (tmp_path / crm_rec.path).read_text()
    assert yaml_text.strip() != "{}", "CRM record YAML must not be empty"
    assert "revenue" in yaml_text and "account_id" in yaml_text

    wb = load_workbook(tmp_path / crm_exp_xlsx.path)
    sheet = wb.active
    assert sheet.max_row >= 1, "CRM export XLSX must have at least a header row"
    all_cells = [c.value for row in sheet.iter_rows() for c in row]
    assert "(empty)" not in all_cells

    csv_text = (tmp_path / crm_exp_csv.path).read_text()
    assert csv_text.strip() != "", "CRM export CSV must not be empty"
    assert "account_id" in csv_text or "revenue" in csv_text, "CRM export CSV must carry real CRM fields"

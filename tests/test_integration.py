from pathlib import Path

import pytest
import yaml

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.generation import pipeline
from broker_retrieval_bench.generation.content import ContentGenerator


@pytest.fixture(autouse=True)
def _fake_content(monkeypatch):
    async def fake(workspace):
        for d in workspace.documents:
            d.text = "synthetic content body"
            d.payload = {"rows": [{"x": 1}], "insured": "Acme"}
        return workspace
    monkeypatch.setattr(ContentGenerator, "generate_all", staticmethod(fake))


def test_end_to_end(tmp_path, base_env, monkeypatch):
    env = {**base_env, "NB_CUSTOMERS": "5", "NB_FILES_PER_CUSTOMER": "8", "RANDOM_SEED": "9"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)

    pipeline.run_seed(Config.from_env(env))

    ws_dir = tmp_path / "synthetic_workspace"
    manifest_path = tmp_path / "manifests" / "workspace_manifest.yaml"
    assert ws_dir.exists() and manifest_path.exists()

    manifest = yaml.safe_load(manifest_path.read_text())
    # --- every manifest document path exists ---
    for d in manifest["documents"]:
        assert (tmp_path / d["path"]).exists(), d["path"]

    # --- every file on disk is in the manifest ---
    manifest_paths = {d["path"] for d in manifest["documents"]}
    for f in ws_dir.rglob("*"):
        if f.is_file():
            assert str(f.relative_to(tmp_path)) in manifest_paths, f

    # --- duplicate relationships coherent ---
    ids = {d["document_id"] for d in manifest["documents"]}
    for d in manifest["documents"]:
        if d["is_duplicate_of"]:
            assert d["is_duplicate_of"] in ids

    # --- file count within tolerance ---
    target = 5 * 8
    assert target * 0.3 <= len(manifest["documents"]) <= target * 3.0

    # --- multiple real formats present ---
    fmts = {d["format"] for d in manifest["documents"]}
    assert {"pdf", "docx", "xlsx", "yaml", "md", "eml", "csv"} <= fmts

    # --- multiple source systems present ---
    sources = {d["source_system"] for d in manifest["documents"]}
    assert {"gmail", "drive", "crm", "carrier_portal", "registry"} <= sources

    # --- sample binary files openable ---
    pdfs = [tmp_path / d["path"] for d in manifest["documents"] if d["format"] == "pdf"]
    assert pdfs and pdfs[0].read_bytes()[:4] == b"%PDF"
    docxs = [tmp_path / d["path"] for d in manifest["documents"] if d["format"] == "docx"]
    import docx
    assert docx.Document(str(docxs[0])).paragraphs
    xlsx_files = [tmp_path / d["path"] for d in manifest["documents"] if d["format"] == "xlsx"]
    from openpyxl import load_workbook
    assert load_workbook(xlsx_files[0]).active.max_row >= 1

    # --- reproducible at structure level for fixed seed ---
    manifest2_dir = tmp_path / "again"
    manifest2_dir.mkdir()
    monkeypatch.chdir(manifest2_dir)
    pipeline.run_seed(Config.from_env(env), force=True)
    m2 = yaml.safe_load((manifest2_dir / "manifests" / "workspace_manifest.yaml").read_text())
    assert [d["document_id"] for d in manifest["documents"]] == [d["document_id"] for d in m2["documents"]]


def test_force_does_not_destroy_old_until_success(tmp_path, base_env, monkeypatch):
    """Old workspace must survive a failed regeneration."""
    env = {**base_env, "NB_CUSTOMERS": "2"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)
    pipeline.run_seed(Config.from_env(env))
    sentinel = tmp_path / "synthetic_workspace" / "SENTINEL_KEEP"
    sentinel.write_text("keep")

    import inspect
    from broker_retrieval_bench.generation import content as contentmod

    async def boom(workspace):
        raise contentmod.ContentGenerationError("simulated failure")
    monkeypatch.setattr(ContentGenerator, "generate_all", staticmethod(boom))
    with pytest.raises(contentmod.ContentGenerationError):
        pipeline.run_seed(Config.from_env(env), force=True)
    # old canonical still present (promotion only happens on success)
    assert (tmp_path / "synthetic_workspace").exists()

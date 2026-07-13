from pathlib import Path

import yaml

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.generation.entities import EntityFactory
from broker_retrieval_bench.generation.noise import NoisePlanner
from broker_retrieval_bench.manifests.manifest import ManifestBuilder


def _ws(base_env, **over):
    env = {**base_env, "NB_CUSTOMERS": "4", **over}
    ws = NoisePlanner.plan(EntityFactory.create(Config.from_env(env)))
    for d in ws.documents:
        d.text = "t"; d.payload = {"x": 1}
    return ws


def test_manifest_has_required_sections(base_env):
    m = ManifestBuilder.build(_ws(base_env))
    for key in ("generation_config", "clients", "accounts", "carriers", "policies",
                "crm_records", "email_threads", "documents"):
        assert key in m


def test_manifest_documents_match_workspace(base_env):
    ws = _ws(base_env)
    m = ManifestBuilder.build(ws)
    assert len(m["documents"]) == len(ws.documents)


def test_write_creates_files(tmp_path, base_env):
    ws = _ws(base_env)
    ManifestBuilder.write(ws, tmp_path)
    assert (tmp_path / "workspace_manifest.yaml").exists()
    assert (tmp_path / "generation_report.md").exists()
    loaded = yaml.safe_load((tmp_path / "workspace_manifest.yaml").read_text())
    assert loaded["generation_config"]["nb_customers"] == 4


def test_report_counters(base_env):
    from broker_retrieval_bench.manifests import report
    ws = _ws(base_env, NB_CUSTOMERS="40")
    m = ManifestBuilder.build(ws)
    md = report.build_report(ws, m, duration_s=12.3)
    assert "stale versions" in md.lower() or "stale" in md.lower()
    assert "OpenRouter model" in md or "text_model" in md

from pathlib import Path

import pytest
from click.testing import CliRunner

from broker_retrieval_bench.cli import cli
from broker_retrieval_bench.generation import pipeline
from broker_retrieval_bench.generation.content import ContentGenerator


@pytest.fixture(autouse=True)
def _fake_content(monkeypatch):
    async def fake(workspace):
        for d in workspace.documents:
            d.text = "synthetic"
            d.payload = {"rows": [{"x": 1}]}
        return workspace
    monkeypatch.setattr(ContentGenerator, "generate_all", staticmethod(fake))


def test_seed_refuses_existing(tmp_path, base_env, monkeypatch):
    (tmp_path / "synthetic_workspace").mkdir()
    for k, v in base_env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    res = runner.invoke(cli, ["seed"])
    assert res.exit_code != 0
    assert "already exists" in res.output.lower() or "refuse" in res.output.lower()


def test_seed_force_regenerates(tmp_path, base_env, monkeypatch):
    (tmp_path / "synthetic_workspace").mkdir()
    (tmp_path / "synthetic_workspace").joinpath("old.txt").write_text("old")
    for k, v in {**base_env, "NB_CUSTOMERS": "3"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    res = runner.invoke(cli, ["seed", "--force"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "manifests" / "workspace_manifest.yaml").exists()


def test_seed_creates_workspace(tmp_path, base_env, monkeypatch):
    for k, v in {**base_env, "NB_CUSTOMERS": "3"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    res = runner.invoke(cli, ["seed"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "synthetic_workspace").exists()
    assert (tmp_path / "manifests" / "workspace_manifest.yaml").exists()

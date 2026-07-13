from pathlib import Path

import pytest

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.generation.entities import EntityFactory
from broker_retrieval_bench.generation.noise import NoisePlanner
from broker_retrieval_bench.workspace.writer import WorkspaceWriter, WorkspaceValidationError


def _fake_content(ws):
    for d in ws.documents:
        d.text = "synthetic content"
        d.payload = {"rows": [{"x": 1}]}
    return ws


def test_write_renders_all_docs(tmp_path, base_env):
    env = {**base_env, "NB_CUSTOMERS": "3"}
    ws = _fake_content(NoisePlanner.plan(EntityFactory.create(Config.from_env(env))))
    staging = tmp_path / "stage"
    WorkspaceWriter.write_to_staging(ws, staging)
    for d in ws.documents:
        assert (staging / d.path).exists()


def test_validate_detects_missing_file(tmp_path, base_env):
    env = {**base_env, "NB_CUSTOMERS": "2"}
    ws = _fake_content(NoisePlanner.plan(EntityFactory.create(Config.from_env(env))))
    staging = tmp_path / "stage"
    WorkspaceWriter.write_to_staging(ws, staging)
    # delete one rendered file
    first = next((staging / d.path) for d in ws.documents)
    first.unlink()
    with pytest.raises(WorkspaceValidationError):
        WorkspaceWriter.validate(staging, ws)


def test_promote_moves_to_canonical(tmp_path, base_env, monkeypatch):
    env = {**base_env, "NB_CUSTOMERS": "2"}
    ws = _fake_content(NoisePlanner.plan(EntityFactory.create(Config.from_env(env))))
    staging = tmp_path / "stage"
    WorkspaceWriter.write_to_staging(ws, staging)
    monkeypatch.chdir(tmp_path)
    WorkspaceWriter.promote(staging, force=True)
    assert (tmp_path / "synthetic_workspace").exists()
    assert not staging.exists()

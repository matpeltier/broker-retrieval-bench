"""Integration tests for gold generation wired into the seed pipeline."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.generation import pipeline
from broker_retrieval_bench.generation.content import ContentGenerator
from broker_retrieval_bench.generation.entities import EntityFactory
from broker_retrieval_bench.generation.noise import NoisePlanner
from broker_retrieval_bench.gold.generator import GoldTaskGenerator
from broker_retrieval_bench.gold.models import load_tasks
from broker_retrieval_bench.gold.writer import write_gold

from ._workspace_factory import build_tiny_workspace


def test_gold_writer_seam_roundtrips(tmp_path: Path) -> None:
    """Gold generator + writer contract produces readable files."""
    dataset = GoldTaskGenerator().generate(build_tiny_workspace(), 50, 42)
    tasks_path, report_path = write_gold(dataset, tmp_path / "gold")

    assert tasks_path.exists()
    assert report_path.exists()
    assert tasks_path.name == "retrieval_tasks.yaml"
    assert report_path.name == "task_generation_report.md"

    loaded = load_tasks(tasks_path)
    assert loaded == dataset.tasks


def test_seed_pipeline_generates_gold(tmp_path: Path, base_env, monkeypatch) -> None:
    """run_seed promotes staged gold files alongside the workspace and manifest."""

    async def fake_generate_all(workspace):
        for doc in workspace.documents:
            doc.text = "synthetic content body"
            doc.payload = {"rows": [{"x": 1}], "insured": "Acme"}
        return workspace

    monkeypatch.setattr(ContentGenerator, "generate_all", staticmethod(fake_generate_all))

    env = {
        **base_env,
        "NB_CUSTOMERS": "3",
        "NB_FILES_PER_CUSTOMER": "4",
        "RANDOM_SEED": "7",
        "NB_RETRIEVAL_TASKS": "10",
    }
    monkeypatch.chdir(tmp_path)

    pipeline.run_seed(Config.from_env(env), force=True)

    gold_dir = tmp_path / "gold"
    tasks_path = gold_dir / "retrieval_tasks.yaml"
    report_path = gold_dir / "task_generation_report.md"
    assert tasks_path.exists(), "gold retrieval_tasks.yaml should exist after seed"
    assert report_path.exists(), "gold task_generation_report.md should exist after seed"

    # YAML is a list, as required by the spec contract.
    raw = yaml.safe_load(tasks_path.read_text(encoding="utf-8"))
    assert isinstance(raw, list)

    loaded = load_tasks(tasks_path)
    assert len(loaded) > 0
    assert [t.task_id for t in loaded] == sorted(t.task_id for t in loaded)

    # The loaded tasks should match a fresh deterministic generation from the same config.
    ws = EntityFactory.create(Config.from_env(env))
    ws = NoisePlanner.plan(ws)
    expected = GoldTaskGenerator().generate(ws, requested_count=10, seed=7)
    assert [t.task_id for t in loaded] == [t.task_id for t in expected.tasks]


def test_seed_refuses_when_gold_exists(tmp_path: Path, base_env, monkeypatch) -> None:
    """run_seed must refuse to overwrite an existing gold dataset without --force."""
    (tmp_path / "gold").mkdir()
    (tmp_path / "gold" / "retrieval_tasks.yaml").write_text("[]\n", encoding="utf-8")
    for k, v in base_env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(pipeline.SeedError):
        pipeline.run_seed(Config.from_env(base_env))

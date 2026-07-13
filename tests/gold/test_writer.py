# tests/gold/test_writer.py
from __future__ import annotations

from pathlib import Path

import yaml

from broker_retrieval_bench.gold.generator import GoldTaskGenerator
from broker_retrieval_bench.gold.models import load_tasks
from broker_retrieval_bench.gold.writer import write_gold
from ._workspace_factory import build_tiny_workspace


def test_write_gold_creates_files(tmp_path: Path):
    ds = GoldTaskGenerator().generate(build_tiny_workspace(), 50, 42)
    tasks_path, report_path = write_gold(ds, tmp_path / "gold")
    assert tasks_path.name == "retrieval_tasks.yaml"
    assert report_path.name == "task_generation_report.md"
    assert tasks_path.exists() and report_path.exists()


def test_write_gold_yaml_is_a_list(tmp_path: Path):
    ds = GoldTaskGenerator().generate(build_tiny_workspace(), 50, 42)
    tasks_path, _ = write_gold(ds, tmp_path / "gold")
    raw = yaml.safe_load(tasks_path.read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    assert len(raw) == ds.produced_count


def test_write_gold_roundtrips_through_load_tasks(tmp_path: Path):
    ds = GoldTaskGenerator().generate(build_tiny_workspace(), 50, 42)
    tasks_path, _ = write_gold(ds, tmp_path / "gold")
    loaded = load_tasks(tasks_path)
    assert [t.task_id for t in loaded] == [t.task_id for t in ds.tasks]


def test_write_gold_is_deterministic(tmp_path: Path):
    ds1 = GoldTaskGenerator().generate(build_tiny_workspace(), 50, 42)
    ds2 = GoldTaskGenerator().generate(build_tiny_workspace(), 50, 42)
    p1, _ = write_gold(ds1, tmp_path / "gold1")
    p2, _ = write_gold(ds2, tmp_path / "gold2")
    assert p1.read_text(encoding="utf-8") == p2.read_text(encoding="utf-8")

"""Tests for the gold task generation pipeline."""
from __future__ import annotations

from broker_retrieval_bench.gold.generator import GoldTaskGenerator

from ._workspace_factory import build_tiny_workspace, build_empty_workspace


def test_generate_returns_dataset():
    w = build_tiny_workspace()
    ds = GoldTaskGenerator().generate(w, requested_count=50, seed=42)
    assert ds.requested_count == 50
    assert ds.produced_count == len(ds.tasks)
    assert ds.generation_seed == 42
    assert ds.produced_count > 0


def test_generate_tasks_sorted_by_id():
    w = build_tiny_workspace()
    ds = GoldTaskGenerator().generate(w, requested_count=50, seed=42)
    ids = [t.task_id for t in ds.tasks]
    assert ids == sorted(ids)


def test_generate_deterministic():
    w = build_tiny_workspace()
    a = GoldTaskGenerator().generate(w, 50, 42)
    b = GoldTaskGenerator().generate(w, 50, 42)
    assert [t.task_id for t in a.tasks] == [t.task_id for t in b.tasks]
    assert [t.required_documents for t in a.tasks] == [t.required_documents for t in b.tasks]


def test_generate_empty_workspace_produces_zero():
    ds = GoldTaskGenerator().generate(build_empty_workspace(), 50, 42)
    assert ds.produced_count == 0
    assert ds.tasks == []


def test_generate_respects_requested_count_cap():
    w = build_tiny_workspace()
    ds = GoldTaskGenerator().generate(w, requested_count=3, seed=42)
    assert ds.produced_count <= 3

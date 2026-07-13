"""Tests for TaskCandidateSelector."""
from __future__ import annotations

from broker_retrieval_bench.gold.candidate_selector import TaskCandidateSelector

from ._workspace_factory import build_tiny_workspace


def test_select_returns_novasys_and_acme():
    w = build_tiny_workspace()
    cands = TaskCandidateSelector().select(w, requested_count=10)
    clients = {c.client_id for c in cands}
    assert "client_novasys" in clients
    assert "client_acme" in clients


def test_select_eo_flag_and_slug():
    w = build_tiny_workspace()
    cands = TaskCandidateSelector().select(w, requested_count=10)
    novasys = next(c for c in cands if c.client_id == "client_novasys")
    assert novasys.is_eo is True
    assert novasys.line_of_business == "professional_liability"
    acme = next(c for c in cands if c.client_id == "client_acme")
    assert acme.is_eo is False
    assert acme.line_of_business == "general_liability"


def test_select_respects_requested_count():
    w = build_tiny_workspace()
    cands = TaskCandidateSelector().select(w, requested_count=1)
    assert len(cands) <= 1


def test_select_deterministic():
    w = build_tiny_workspace()
    a = TaskCandidateSelector().select(w, requested_count=10)
    b = TaskCandidateSelector().select(w, requested_count=10)
    assert [c.account_id for c in a] == [c.account_id for c in b]


def test_select_prefers_eo_for_80_20():
    w = build_tiny_workspace()
    cands = TaskCandidateSelector().select(w, requested_count=5)
    eo = sum(1 for c in cands if c.is_eo)
    non_eo = len(cands) - eo
    # with 2 clients expanded by family multiplicity, EO should dominate
    assert eo >= non_eo

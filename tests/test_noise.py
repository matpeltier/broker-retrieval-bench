import pytest

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.generation.entities import EntityFactory
from broker_retrieval_bench.generation.noise import NoisePlanner


def test_plan_creates_documents(base_env):
    env = {**base_env, "NB_CUSTOMERS": "6"}
    ws = EntityFactory.create(Config.from_env(env))
    ws = NoisePlanner.plan(ws)
    assert len(ws.documents) > 0
    # documents span multiple source systems
    sources = {d.source_system for d in ws.documents}
    assert sources >= {"drive", "crm", "gmail", "carrier_portal", "registry"}


def test_plan_is_deterministic(base_env):
    env = {**base_env, "NB_CUSTOMERS": "6"}
    ws1 = NoisePlanner.plan(EntityFactory.create(Config.from_env(env)))
    ws2 = NoisePlanner.plan(EntityFactory.create(Config.from_env(env)))
    assert [d.document_id for d in ws1.documents] == [d.document_id for d in ws2.documents]


def test_duplicate_points_to_existing_original(base_env):
    env = {**base_env, "NB_CUSTOMERS": "20", "RANDOM_SEED": "3"}
    ws = NoisePlanner.plan(EntityFactory.create(Config.from_env(env)))
    doc_ids = {d.document_id for d in ws.documents}
    for d in ws.documents:
        if d.is_duplicate_of is not None:
            assert d.is_duplicate_of in doc_ids


def test_each_noise_tag_present_at_scale(base_env):
    env = {**base_env, "NB_CUSTOMERS": "40"}
    ws = NoisePlanner.plan(EntityFactory.create(Config.from_env(env)))
    tags = {t for d in ws.documents for t in d.noise_tags}
    for required in ["stale_version", "duplicate", "missing_loss_history", "contradictory_revenue", "distractor"]:
        assert required in tags


def test_file_count_within_tolerance(base_env):
    env = {**base_env, "NB_CUSTOMERS": "20", "NB_FILES_PER_CUSTOMER": "10"}
    ws = NoisePlanner.plan(EntityFactory.create(Config.from_env(env)))
    target = 20 * 10
    # generous tolerance because noise adds/removes files
    assert target * 0.3 <= len(ws.documents) <= target * 3.0


def test_all_document_paths_are_unique(base_env):
    # Every Document must map to a distinct filesystem path; otherwise rendering
    # overwrites one document with another and the manifest can no longer be the
    # source of truth. Verified at production scale (N=100, seed 42).
    cfg = Config.from_env({**base_env, "NB_CUSTOMERS": "100"})
    ws = NoisePlanner.plan(EntityFactory.create(cfg))
    paths = [d.path for d in ws.documents]
    assert len(set(paths)) == len(paths), (
        f"{len(paths) - len(set(paths))} duplicate document path(s) detected"
    )

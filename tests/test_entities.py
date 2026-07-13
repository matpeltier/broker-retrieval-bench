import pytest

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.generation.entities import EntityFactory


def test_create_is_deterministic(base_env):
    env = {**base_env, "NB_CUSTOMERS": "8", "RANDOM_SEED": "7"}
    ws1 = EntityFactory.create(Config.from_env(env))
    ws2 = EntityFactory.create(Config.from_env(env))
    assert [c.client_id for c in ws1.clients] == [c.client_id for c in ws2.clients]
    assert ws1.clients[0].model_dump() == ws2.clients[0].model_dump()


def test_counts_match_config(base_env):
    env = {**base_env, "NB_CUSTOMERS": "10"}
    ws = EntityFactory.create(Config.from_env(env))
    assert len(ws.clients) == 10
    assert len(ws.accounts) == 10
    assert len(ws.carriers) >= 4


def test_account_links_to_client_and_carrier(base_env):
    ws = EntityFactory.create(Config.from_env(base_env))
    acct = ws.accounts[0]
    client_ids = {c.client_id for c in ws.clients}
    carrier_ids = {c.carrier_id for c in ws.carriers}
    assert acct.client_id in client_ids
    assert acct.current_carrier in carrier_ids


def test_eo_line_present_as_target(base_env):
    ws = EntityFactory.create(Config.from_env(base_env))
    eo_clients = [a for a in ws.accounts if "E&O" in a.active_lines or "Professional Liability" in a.active_lines]
    assert len(eo_clients) > 0

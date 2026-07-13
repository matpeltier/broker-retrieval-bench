import pytest
from broker_retrieval_bench.config import Config, ConfigError


def test_defaults_applied(base_env):
    cfg = Config.from_env(base_env)
    assert cfg.openrouter_api_key == "test-key"
    assert cfg.text_model == "test/model"
    assert cfg.nb_customers == 100
    assert cfg.nb_files_per_customer == 10
    assert cfg.random_seed == 42
    assert cfg.gen_concurrency == 5


def test_env_overrides(base_env, monkeypatch):
    env = {**base_env, "NB_CUSTOMERS": "5", "RANDOM_SEED": "7", "GEN_CONCURRENCY": "2"}
    cfg = Config.from_env(env)
    assert cfg.nb_customers == 5
    assert cfg.random_seed == 7
    assert cfg.gen_concurrency == 2


def test_missing_required_raises():
    with pytest.raises(ConfigError) as exc:
        Config.from_env({})
    assert "OPENROUTER_API_KEY" in str(exc.value)


def test_missing_model_raises(base_env):
    with pytest.raises(ConfigError) as exc:
        Config.from_env({k: v for k, v in base_env.items() if k != "BROKER_SEED_TEXT_MODEL"})
    assert "BROKER_SEED_TEXT_MODEL" in str(exc.value)

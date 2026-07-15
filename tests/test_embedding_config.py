import pytest
from broker_retrieval_bench.retrieval.embedding_config import EmbeddingConfig, EmbeddingConfigError


def _base_env(**overrides):
    env = {"OPENROUTER_API_KEY": "k", "BROKER_EMBEDDING_MODEL": "emb/model"}
    env.update(overrides)
    return env


def test_from_env_required_fields():
    cfg = EmbeddingConfig.from_env(_base_env())
    assert cfg.openrouter_api_key == "k"
    assert cfg.embedding_model == "emb/model"
    assert cfg.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert cfg.embedding_batch_size == 32
    assert cfg.embedding_concurrency == 3
    assert cfg.hybrid_rrf_k == 60
    assert cfg.hybrid_bm25_candidates == 50
    assert cfg.hybrid_vector_candidates == 50


def test_from_env_overrides():
    cfg = EmbeddingConfig.from_env(_base_env(
        EMBEDDING_BATCH_SIZE="8", EMBEDDING_CONCURRENCY="1",
        HYBRID_RRF_K="10", HYBRID_BM25_CANDIDATES="20", HYBRID_VECTOR_CANDIDATES="30",
        OPENROUTER_BASE_URL="https://example.com",
    ))
    assert cfg.embedding_batch_size == 8
    assert cfg.embedding_concurrency == 1
    assert cfg.hybrid_rrf_k == 10
    assert cfg.hybrid_bm25_candidates == 20
    assert cfg.hybrid_vector_candidates == 30
    assert cfg.openrouter_base_url == "https://example.com"


def test_from_env_missing_api_key():
    with pytest.raises(EmbeddingConfigError):
        EmbeddingConfig.from_env({"BROKER_EMBEDDING_MODEL": "m"})


def test_from_env_missing_model():
    with pytest.raises(EmbeddingConfigError):
        EmbeddingConfig.from_env({"OPENROUTER_API_KEY": "k"})


def test_from_env_invalid_int():
    with pytest.raises(EmbeddingConfigError):
        EmbeddingConfig.from_env(_base_env(EMBEDDING_BATCH_SIZE="not-an-int"))

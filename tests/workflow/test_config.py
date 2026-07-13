import pytest

from broker_retrieval_bench.workflow.config import WorkflowConfig, WorkflowConfigError


def _base_env(**overrides):
    return {
        "OPENROUTER_API_KEY": "test-key",
        "BROKER_EVAL_MODEL": "eval/model",
        "BROKER_JUDGE_MODEL": "judge/model",
        **overrides,
    }


def test_from_env_success_all_vars() -> None:
    env = _base_env(
        WORKFLOW_GEN_CONCURRENCY="5",
        WORKFLOW_MAX_CONTEXT_CHARS="10000",
        WORKFLOW_MAX_TASKS="7",
        WORKFLOW_TOP_K="20",
    )
    cfg = WorkflowConfig.from_env(env)
    assert cfg.openrouter_api_key == "test-key"
    assert cfg.eval_model == "eval/model"
    assert cfg.judge_model == "judge/model"
    assert cfg.gen_concurrency == 5
    assert cfg.max_context_chars == 10000
    assert cfg.max_tasks == 7
    assert cfg.top_k == 20


def test_from_env_defaults_when_optionals_absent() -> None:
    cfg = WorkflowConfig.from_env(_base_env())
    assert cfg.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert cfg.gen_concurrency == 3
    assert cfg.max_context_chars == 60000
    assert cfg.max_tasks is None
    assert cfg.top_k == 10


def test_missing_openrouter_api_key_raises() -> None:
    env = _base_env()
    del env["OPENROUTER_API_KEY"]
    with pytest.raises(WorkflowConfigError) as exc:
        WorkflowConfig.from_env(env)
    assert "OPENROUTER_API_KEY" in str(exc.value)


def test_missing_eval_model_raises() -> None:
    env = _base_env()
    del env["BROKER_EVAL_MODEL"]
    with pytest.raises(WorkflowConfigError) as exc:
        WorkflowConfig.from_env(env)
    assert "BROKER_EVAL_MODEL" in str(exc.value)


def test_missing_judge_model_raises() -> None:
    env = _base_env()
    del env["BROKER_JUDGE_MODEL"]
    with pytest.raises(WorkflowConfigError) as exc:
        WorkflowConfig.from_env(env)
    assert "BROKER_JUDGE_MODEL" in str(exc.value)


def test_invalid_int_raises() -> None:
    with pytest.raises(WorkflowConfigError) as exc:
        WorkflowConfig.from_env(_base_env(WORKFLOW_GEN_CONCURRENCY="abc"))
    assert "WORKFLOW_GEN_CONCURRENCY" in str(exc.value)
    assert "must be an integer" in str(exc.value)


def test_gen_concurrency_below_one_invalid() -> None:
    with pytest.raises(WorkflowConfigError):
        WorkflowConfig.from_env(_base_env(WORKFLOW_GEN_CONCURRENCY="0"))


def test_max_context_chars_zero_invalid() -> None:
    with pytest.raises(WorkflowConfigError):
        WorkflowConfig.from_env(_base_env(WORKFLOW_MAX_CONTEXT_CHARS="0"))


def test_top_k_below_one_invalid() -> None:
    with pytest.raises(WorkflowConfigError):
        WorkflowConfig.from_env(_base_env(WORKFLOW_TOP_K="0"))


def test_empty_env_dict_uses_defaults_for_optional() -> None:
    cfg = WorkflowConfig.from_env(_base_env(WORKFLOW_MAX_TASKS=""))
    assert cfg.max_tasks is None

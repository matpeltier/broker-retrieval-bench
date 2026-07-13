from broker_retrieval_bench import paths
from broker_retrieval_bench.config import Config, ConfigError


def test_gold_paths():
    assert paths.GOLD_DIR == "gold"
    assert paths.GOLD_TASKS_PATH == "gold/retrieval_tasks.yaml"
    assert paths.GOLD_REPORT_PATH == "gold/task_generation_report.md"


def test_config_default_nb_retrieval_tasks(base_env):
    cfg = Config.from_env(base_env)
    assert cfg.nb_retrieval_tasks == 50


def test_config_nb_retrieval_tasks_override(base_env):
    base_env["NB_RETRIEVAL_TASKS"] = "17"
    cfg = Config.from_env(base_env)
    assert cfg.nb_retrieval_tasks == 17


def test_config_nb_retrieval_tasks_invalid(base_env):
    base_env["NB_RETRIEVAL_TASKS"] = "lots"
    try:
        Config.from_env(base_env)
    except ConfigError:
        return
    raise AssertionError("expected ConfigError for non-integer NB_RETRIEVAL_TASKS")

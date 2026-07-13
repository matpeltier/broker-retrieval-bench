import os
import pytest


@pytest.fixture
def base_env():
    return {
        "OPENROUTER_API_KEY": "test-key",
        "BROKER_SEED_TEXT_MODEL": "test/model",
    }

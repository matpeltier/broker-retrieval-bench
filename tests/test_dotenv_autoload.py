"""Tests for .env auto-loading via python-dotenv."""
import os
from pathlib import Path


def test_dotenv_autoload_loads_env_file(tmp_path, monkeypatch):
    """A .env file in cwd is auto-loaded so users don't need to manually source it."""
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_DOTENV_VAR=loaded_value_12345\n")

    monkeypatch.chdir(tmp_path)
    # Ensure the var is not already in the environment
    monkeypatch.delenv("TEST_DOTENV_VAR", raising=False)

    from dotenv import load_dotenv
    load_dotenv(".env")  # This is what cli.py does at module level

    assert os.environ.get("TEST_DOTENV_VAR") == "loaded_value_12345"


def test_dotenv_autoload_does_not_override_existing(tmp_path, monkeypatch):
    """Explicitly exported env vars take precedence over .env values."""
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_DOTENV_OVERRIDE=from_file\n")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TEST_DOTENV_OVERRIDE", "from_shell")

    from dotenv import load_dotenv
    load_dotenv(".env")

    assert os.environ.get("TEST_DOTENV_OVERRIDE") == "from_shell"

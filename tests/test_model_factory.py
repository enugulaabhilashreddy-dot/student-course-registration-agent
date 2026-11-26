"""Tests for environment-driven model configuration."""

import pytest

from app.agent import model_factory
from app.agent.model_factory import ModelConfigurationError, load_model_settings


def set_valid_settings(monkeypatch):
    monkeypatch.setattr(model_factory, "load_dotenv", lambda: False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:4000/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_STRUCTURED_OUTPUT_METHOD", "json_schema")


def test_load_model_settings_reads_environment(monkeypatch):
    set_valid_settings(monkeypatch)

    settings = load_model_settings()

    assert settings.base_url == "http://localhost:4000/v1"
    assert settings.model == "test-model"
    assert settings.api_key == "test-key"
    assert settings.structured_output_method == "json_schema"


@pytest.mark.parametrize("missing", ["OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY"])
def test_load_model_settings_requires_credentials_and_endpoint(monkeypatch, missing):
    set_valid_settings(monkeypatch)
    monkeypatch.delenv(missing)

    with pytest.raises(ModelConfigurationError):
        load_model_settings()


def test_load_model_settings_rejects_invalid_url(monkeypatch):
    set_valid_settings(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", "not-a-url")

    with pytest.raises(ModelConfigurationError, match="absolute HTTP or HTTPS"):
        load_model_settings()


def test_load_model_settings_rejects_unknown_structured_output_method(monkeypatch):
    set_valid_settings(monkeypatch)
    monkeypatch.setenv("OPENAI_STRUCTURED_OUTPUT_METHOD", "automatic")

    with pytest.raises(ModelConfigurationError, match="must be one of"):
        load_model_settings()


def test_create_chat_model_uses_environment_configuration(monkeypatch):
    set_valid_settings(monkeypatch)
    captured = {}

    def fake_chat_openai(**kwargs):
        captured.update(kwargs)
        return "model-instance"

    monkeypatch.setattr(model_factory, "ChatOpenAI", fake_chat_openai)

    result = model_factory.create_chat_model()

    assert result == "model-instance"
    assert captured["base_url"] == "http://localhost:4000/v1"
    assert captured["model"] == "test-model"
    assert captured["api_key"] == "test-key"
    assert captured["use_responses_api"] is False
    assert "temperature" not in captured

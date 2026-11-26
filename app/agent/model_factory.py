"""Environment-based configuration for an OpenAI-compatible chat endpoint."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlparse

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

StructuredOutputMethod = Literal["json_schema", "function_calling", "json_mode"]
_SUPPORTED_METHODS = {"json_schema", "function_calling", "json_mode"}


class ModelConfigurationError(ValueError):
    """Raised when required model settings are absent or invalid."""


@dataclass(frozen=True)
class ModelSettings:
    """Runtime settings for the configured chat endpoint."""

    base_url: str
    model: str
    api_key: str
    structured_output_method: StructuredOutputMethod


def load_model_settings() -> ModelSettings:
    """Load endpoint configuration from environment variables or project .env."""
    load_dotenv()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    model = os.getenv("OPENAI_MODEL", "").strip()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    method = os.getenv("OPENAI_STRUCTURED_OUTPUT_METHOD", "json_schema").strip()

    if not base_url:
        raise ModelConfigurationError("OPENAI_BASE_URL is required.")
    parsed_url = urlparse(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ModelConfigurationError("OPENAI_BASE_URL must be an absolute HTTP or HTTPS URL.")
    if not model:
        raise ModelConfigurationError("OPENAI_MODEL is required.")
    if not api_key:
        raise ModelConfigurationError("OPENAI_API_KEY is required; store it in .env, not source code.")
    if method not in _SUPPORTED_METHODS:
        choices = ", ".join(sorted(_SUPPORTED_METHODS))
        raise ModelConfigurationError(f"OPENAI_STRUCTURED_OUTPUT_METHOD must be one of: {choices}.")

    return ModelSettings(
        base_url=base_url,
        model=model,
        api_key=api_key,
        structured_output_method=method,  # type: ignore[arg-type]
    )


def create_chat_model() -> ChatOpenAI:
    """Create the configured LangChain chat model without hardcoded credentials."""
    settings = load_model_settings()
    return ChatOpenAI(
        model=settings.model,
        base_url=settings.base_url,
        api_key=settings.api_key,
        timeout=30,
        max_retries=2,
        use_responses_api=False,
    )

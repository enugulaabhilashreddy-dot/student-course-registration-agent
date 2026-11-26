"""Langfuse tracing that records operational metadata, never conversation data.

The standard LangChain callback handler records prompts and results. This
module intentionally uses a small callback that only records model identity,
timing, token counts, and generic error status.
"""

from __future__ import annotations

import contextvars
import hashlib
import hmac
import os
from contextlib import contextmanager
from typing import Any, Iterator

from langchain_core.callbacks import BaseCallbackHandler

_CLIENT: contextvars.ContextVar[Any | None] = contextvars.ContextVar("langfuse_client", default=None)


def initialize_langfuse() -> Any | None:
    """Create the SDK client when fully configured; otherwise tracing is off."""
    from dotenv import load_dotenv

    load_dotenv()
    if os.getenv("LANGFUSE_TRACING_ENABLED", "true").strip().casefold() in {"0", "false", "no", "off"}:
        return None
    required = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_SESSION_HASH_KEY")
    if not all(os.getenv(key, "").strip() for key in required):
        return None
    try:
        from langfuse import get_client

        return get_client()
    except Exception:
        # Keep local/test deployments functional when optional telemetry is not installed.
        return None


def close_langfuse(client: Any | None) -> None:
    """Flush buffered observations during application shutdown."""
    if client is None:
        return
    try:
        client.flush()
    except Exception:
        # Telemetry shutdown must not prevent application shutdown.
        return


def pseudonymous_session_id(thread_id: str, secret: str | None = None) -> str:
    """Return a stable, non-reversible session label for a conversation ID."""
    key = (secret if secret is not None else os.getenv("LANGFUSE_SESSION_HASH_KEY", "")).encode("utf-8")
    if not key:
        raise ValueError("LANGFUSE_SESSION_HASH_KEY is required to derive a telemetry session ID.")
    return hmac.new(key, thread_id.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


@contextmanager
def bind_client(client: Any | None) -> Iterator[None]:
    token = _CLIENT.set(client)
    try:
        yield
    finally:
        _CLIENT.reset(token)


def safe_update(observation_handle: Any | None, **attributes: Any) -> None:
    """Apply optional telemetry attributes without affecting application work."""
    if observation_handle is None:
        return
    try:
        observation_handle.update(**attributes)
    except Exception:
        return


@contextmanager
def observation(name: str, *, kind: str = "span", metadata: dict[str, str] | None = None) -> Iterator[Any | None]:
    """Create an observation with safe, allowlisted metadata and no I/O payload."""
    client = _CLIENT.get()
    if client is None:
        yield None
        return
    try:
        manager = client.start_as_current_observation(
            as_type=kind,
            name=name,
            metadata=metadata or {},
        )
        span = manager.__enter__()
    except Exception:
        # A telemetry outage must never block a chat or a registration action.
        yield None
        return
    try:
        yield span
    except Exception:
        try:
            safe_update(
                span,
                output={"result_category": "operation_failed"},
                level="ERROR",
                status_message="operation_failed",
            )
            try:
                manager.__exit__(None, None, None)
            except Exception:
                pass
        finally:
            raise
    else:
        try:
            manager.__exit__(None, None, None)
        except Exception:
            pass


@contextmanager
def trace_turn(client: Any | None, session_id: str) -> Iterator[None]:
    """Start a content-free turn trace and pseudonymous conversation session."""
    if client is None:
        yield
        return
    try:
        from langfuse import propagate_attributes
    except Exception:
        yield
        return

    error: Exception | None = None
    with bind_client(client):
        try:
            manager = client.start_as_current_observation(
                as_type="span",
                name="student-course-registration.turn",
                metadata={"component": "student-course-registration-agent"},
            )
            root = manager.__enter__()
        except Exception:
            yield
            return
        try:
            with propagate_attributes(
                trace_name="student-course-registration.turn",
                session_id=session_id,
                metadata={"component": "student-course-registration-agent"},
            ):
                yield
        except Exception as caught:
            error = caught
            try:
                safe_update(root, level="ERROR", status_message="turn_failed")
            finally:
                try:
                    manager.__exit__(None, None, None)
                except Exception:
                    pass
        else:
            try:
                manager.__exit__(None, None, None)
            except Exception:
                pass
    if error is not None:
        raise error


def _usage_counts(result: Any) -> dict[str, int]:
    """Extract numeric usage only; never inspect model inputs or generated text."""
    usage: Any = None
    for generation_group in getattr(result, "generations", ()) or ():
        generations = generation_group if isinstance(generation_group, (list, tuple)) else (generation_group,)
        for generation in generations:
            message = getattr(generation, "message", None)
            usage = getattr(message, "usage_metadata", None)
            if usage:
                break
        if usage:
            break
    if not usage:
        output = getattr(result, "llm_output", None) or {}
        usage = output.get("token_usage") or output.get("usage") or {}
    if not isinstance(usage, dict):
        return {}
    result_counts: dict[str, int] = {}
    for target, keys in {
        "input": ("input_tokens", "prompt_tokens"),
        "output": ("output_tokens", "completion_tokens"),
        "total": ("total_tokens",),
    }.items():
        value = next((usage.get(key) for key in keys if usage.get(key) is not None), None)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            result_counts[target] = value
    return result_counts


class SafeGenerationCallback(BaseCallbackHandler):
    """LangChain callback that emits generation metrics without prompt/result data."""

    raise_error = False

    def __init__(self, client: Any, model_name: str | None = None):
        self.client = client
        configured_name = model_name or os.getenv("OPENAI_MODEL")
        self.model_name = configured_name.strip() if isinstance(configured_name, str) and configured_name.strip() else None
        self._observations: dict[Any, Any] = {}

    def _start(self, serialized: dict[str, Any], run_id: Any, **_: Any) -> None:
        kwargs = serialized.get("kwargs", {}) if isinstance(serialized, dict) else {}
        model = kwargs.get("model") or kwargs.get("model_name") or self.model_name
        if not isinstance(model, str) or len(model) > 120:
            model = "configured-chat-model"
        try:
            observation_context = self.client.start_as_current_observation(
                as_type="generation",
                name="chat-model.invoke",
                model=model,
                metadata={"component": "student-course-registration-agent"},
            )
            generation = observation_context.__enter__()
            self._observations[run_id] = (observation_context, generation)
        except Exception:
            self._observations.pop(run_id, None)

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], *, run_id: Any, **kwargs: Any) -> None:
        self._start(serialized, run_id, **kwargs)

    def on_chat_model_start(self, serialized: dict[str, Any], messages: list[Any], *, run_id: Any, **kwargs: Any) -> None:
        self._start(serialized, run_id, **kwargs)

    def on_llm_end(self, response: Any, *, run_id: Any, **_: Any) -> None:
        item = self._observations.pop(run_id, None)
        if item is None:
            return
        observation_context, generation = item
        try:
            if generation is not None:
                counts = _usage_counts(response)
                if counts:
                    generation.update(usage_details=counts)
        except Exception:
            pass
        finally:
            try:
                observation_context.__exit__(None, None, None)
            except Exception:
                pass

    def on_llm_error(self, error: BaseException, *, run_id: Any, **_: Any) -> None:
        item = self._observations.pop(run_id, None)
        if item is None:
            return
        observation_context, generation = item
        try:
            if generation is not None:
                generation.update(level="ERROR", status_message="model_call_failed")
            observation_context.__exit__(None, None, None)
        except Exception:
            pass

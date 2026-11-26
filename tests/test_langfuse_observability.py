"""Privacy and lifecycle tests for optional Langfuse instrumentation."""

from __future__ import annotations

import json
import sys
from contextvars import ContextVar
from contextlib import contextmanager
from types import ModuleType

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from app.agent.graph import _safe_node_input, _safe_node_output, _traced_node, build_collection_graph
from app.main import create_app
from app.observability.langfuse import (
    SafeGenerationCallback,
    bind_client,
    initialize_langfuse,
    observation,
    pseudonymous_session_id,
)
from app.schemas.intents import IntentAction, MessageAnalysis


class FakeObservation:
    def __init__(self, record):
        self.record = record

    def update(self, **values):
        self.record.update(values)


class FakeObservationContext:
    def __init__(self, client, record):
        self.client = client
        self.record = record
        self.token = None

    def __enter__(self):
        self.token = self.client._active_observation.set(self.record)
        return FakeObservation(self.record)

    def __exit__(self, *_args):
        if self.token is not None:
            self.client._active_observation.reset(self.token)
        return False


class FakeLangfuse:
    def __init__(self):
        self.records = []
        self.flushed = False
        self._active_observation = ContextVar("fake_langfuse_active_observation", default=None)

    def start_as_current_observation(self, **attributes):
        parent = self._active_observation.get()
        record = {
            **attributes,
            "observation_id": len(self.records),
            "parent_id": parent["observation_id"] if parent is not None else None,
            "parent_name": parent.get("name") if parent is not None else None,
        }
        self.records.append(record)
        return FakeObservationContext(self, self.records[-1])

    def flush(self):
        self.flushed = True


def _fake_langfuse_module(client):
    module = ModuleType("langfuse")

    @contextmanager
    def propagate_attributes(**attributes):
        _SESSION_ATTRIBUTES.append(attributes)
        current = client._active_observation.get()
        if current is not None:
            current.update(attributes)
        yield

    module.propagate_attributes = propagate_attributes
    return module


_SESSION_ATTRIBUTES = []


def test_pseudonymous_session_is_stable_and_does_not_expose_thread_id():
    raw_thread_id = "thread-with-student-identifying-content"
    first = pseudonymous_session_id(raw_thread_id, "test-only-key")

    assert first == pseudonymous_session_id(raw_thread_id, "test-only-key")
    assert first != pseudonymous_session_id(raw_thread_id, "different-key")
    assert raw_thread_id not in first


def test_node_summaries_omit_student_and_registration_values():
    private_values = ["STUDENT_NAME_SENTINEL", "STUDENT_ID_SENTINEL", "COURSE_ID_SENTINEL", "REGISTRATION_ID_SENTINEL"]
    state = {
        "student_name": private_values[0],
        "student_id": private_values[1],
        "course_id": private_values[2],
        "score": 93,
        "messages": [AIMessage(content="MESSAGE_CONTENT_SENTINEL")],
        "registration_status": "registered",
        "registration_result": {
            "registration_id": private_values[3],
            "student_name": private_values[0],
        },
        "missing_fields": [],
    }
    output = {
        "registration_status": "registered",
        "registration_result": state["registration_result"],
        "messages": [AIMessage(content="RESPONSE_CONTENT_SENTINEL")],
        "validation_errors": ["ERROR_CONTENT_SENTINEL"],
    }

    serialized = json.dumps({"input": _safe_node_input(state), "output": _safe_node_output(output)})

    for private_value in [*private_values, "MESSAGE_CONTENT_SENTINEL", "RESPONSE_CONTENT_SENTINEL", "ERROR_CONTENT_SENTINEL", "93"]:
        assert private_value not in serialized
    assert '"registration_status": "registered"' in serialized
    assert '"result_category": "registered"' in serialized


def test_langfuse_is_disabled_without_all_credentials(monkeypatch):
    # Do not let a developer's local .env populate credentials during this test.
    monkeypatch.setattr("dotenv.load_dotenv", lambda: None)
    for key in (
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_SESSION_HASH_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    assert initialize_langfuse() is None


def test_generation_callback_records_usage_without_prompt_or_completion():
    client = FakeLangfuse()
    callback = SafeGenerationCallback(client)
    prompt_secret = "PROMPT_STUDENT_NAME_SENTINEL"
    completion_secret = "COMPLETION_STUDENT_ID_SENTINEL"

    callback.on_chat_model_start(
        {"kwargs": {"model": "configured-model"}},
        [[AIMessage(content=prompt_secret)]],
        run_id="successful-run",
    )
    response = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content=completion_secret,
                        usage_metadata={"input_tokens": 23, "output_tokens": 11, "total_tokens": 34},
                    )
                )
            ]
        ]
    )
    callback.on_llm_end(response, run_id="successful-run")

    serialized = json.dumps(client.records)
    assert prompt_secret not in serialized
    assert completion_secret not in serialized
    assert client.records[0]["name"] == "chat-model.invoke"
    assert client.records[0]["as_type"] == "generation"
    assert client.records[0]["model"] == "configured-model"
    assert client.records[0]["usage_details"] == {"input": 23, "output": 11, "total": 34}


def test_generation_callback_uses_configured_model_if_serialization_omits_it(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "configured-model-fallback")
    client = FakeLangfuse()
    callback = SafeGenerationCallback(client)

    callback.on_llm_start({"kwargs": {}}, ["PRIVATE_PROMPT"], run_id="fallback-run")
    callback.on_llm_error(RuntimeError("PRIVATE_ERROR"), run_id="fallback-run")

    assert client.records[0]["model"] == "configured-model-fallback"


def test_generation_callback_redacts_exception_details():
    client = FakeLangfuse()
    callback = SafeGenerationCallback(client)
    secret = "ERROR_CONTAINS_STUDENT_PRIVATE_DATA"
    callback.on_llm_start({"kwargs": {"model": "configured-model"}}, [secret], run_id="failed-run")
    callback.on_llm_error(RuntimeError(secret), run_id="failed-run")

    serialized = json.dumps(client.records)
    assert secret not in serialized
    assert client.records[0]["status_message"] == "model_call_failed"


def test_tool_observation_marks_failure_without_exception_details():
    client = FakeLangfuse()
    secret = "TOOL_EXCEPTION_PRIVATE_SENTINEL"

    with bind_client(client):
        try:
            with observation("tool.registration.register"):
                raise RuntimeError(secret)
        except RuntimeError:
            pass

    serialized = json.dumps(client.records)
    assert secret not in serialized
    assert client.records[0]["level"] == "ERROR"
    assert client.records[0]["status_message"] == "operation_failed"


def test_node_marks_handled_error_with_safe_category_only():
    client = FakeLangfuse()
    secret = "HANDLED_ERROR_PRIVATE_SENTINEL"
    node = _traced_node("test_node", lambda _state: {"validation_errors": [secret]})

    with bind_client(client):
        node({"messages": [AIMessage(content="PRIVATE_MESSAGE_SENTINEL")]})

    serialized = json.dumps(client.records)
    assert secret not in serialized
    assert "PRIVATE_MESSAGE_SENTINEL" not in serialized
    assert client.records[0]["output"]["result_category"] == "handled_error"
    assert client.records[0]["level"] == "ERROR"
    assert client.records[0]["status_message"] == "node_handled_error"


def test_api_trace_contains_safe_graph_nodes_and_hashed_session(monkeypatch):
    client = FakeLangfuse()
    monkeypatch.setenv("LANGFUSE_SESSION_HASH_KEY", "test-only-key")
    monkeypatch.setattr("app.main.initialize_langfuse", lambda: client)
    monkeypatch.setitem(sys.modules, "langfuse", _fake_langfuse_module(client))
    _SESSION_ATTRIBUTES.clear()

    user_message = "HELLO_STUDENT_NAME_SENTINEL"
    graph = build_collection_graph(
        intent_classifier=lambda _message, _state: MessageAnalysis(
            actions=[
                IntentAction(
                    kind="course_count",
                    course_references=[],
                    list_scope="all",
                    student_id=None,
                    score=None,
                )
            ],
            ambiguous=False,
        ),
        course_loader=lambda: [],
        available_courses_loader=lambda: [],
    )
    thread_id = "raw-thread-id-sentinel"
    with TestClient(create_app(graph=graph)) as http:
        response = http.post("/chat", json={"thread_id": thread_id, "message": user_message})

    assert response.status_code == 200
    assert _SESSION_ATTRIBUTES[0]["session_id"] == pseudonymous_session_id(thread_id, "test-only-key")
    assert thread_id not in json.dumps(_SESSION_ATTRIBUTES)
    serialized = json.dumps(client.records)
    assert "graph.node.classify_intent" in serialized
    assert "graph.node.answer_inquiries" in serialized
    root = next(item for item in client.records if item["name"] == "student-course-registration.turn")
    classify = next(item for item in client.records if item["name"] == "graph.node.classify_intent")
    inquiry = next(item for item in client.records if item["name"] == "graph.node.answer_inquiries")
    catalogue = next(item for item in client.records if item["name"] == "tool.course_catalogue.load")
    assert root["session_id"] == pseudonymous_session_id(thread_id, "test-only-key")
    assert classify["parent_id"] == root["observation_id"]
    assert inquiry["parent_id"] == root["observation_id"]
    assert catalogue["parent_id"] == inquiry["observation_id"]
    assert classify["input"]["registration_status"] == "not_started"
    assert classify["output"]["result_category"] == "intent_classified"
    assert inquiry["output"]["result_category"] == "replied"
    assert catalogue["output"] == {"result_category": "loaded", "item_count": 0}
    assert user_message not in serialized
    assert thread_id not in serialized
    assert client.flushed

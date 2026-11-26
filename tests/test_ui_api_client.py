"""Tests for the Streamlit-to-FastAPI HTTP client."""

import json

import httpx
import pytest

from app.ui.api_client import AgentApiClient, ApiClientError


def make_client(handler):
    """Create an isolated client backed by an HTTPX mock transport."""
    return AgentApiClient(
        "http://agent.test",
        transport=httpx.MockTransport(handler),
    )


def test_client_calls_health_courses_and_chat_endpoints():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/courses":
            return httpx.Response(200, json={"courses": [{"course_id": "C101"}]})
        if request.url.path == "/chat":
            assert json.loads(request.content) == {"thread_id": "thread-a", "message": "Hello"}
            return httpx.Response(200, json={"reply": "Hi", "thread_id": "thread-a"})
        raise AssertionError(f"Unexpected request: {request.url}")

    client = make_client(handler)
    try:
        assert client.health() == {"status": "ok"}
        assert client.get_courses() == [{"course_id": "C101"}]
        assert client.send_message("thread-a", "Hello")["reply"] == "Hi"
    finally:
        client.close()


def test_conversation_path_encodes_thread_id_and_404_means_new_thread():
    requested_paths = []

    def handler(request):
        requested_paths.append(request.url.raw_path)
        return httpx.Response(404, json={"detail": "Conversation not found."})

    client = make_client(handler)
    try:
        assert client.get_conversation("thread/one") is None
    finally:
        client.close()

    assert requested_paths == [b"/conversation/thread%2Fone"]


def test_client_surfaces_api_error_detail_and_status_code():
    client = make_client(
        lambda _request: httpx.Response(503, json={"detail": "Service unavailable."})
    )
    try:
        with pytest.raises(ApiClientError, match="Service unavailable") as error:
            client.health()
    finally:
        client.close()

    assert error.value.status_code == 503


def test_client_converts_connection_errors_to_actionable_message():
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    client = make_client(handler)
    try:
        with pytest.raises(ApiClientError, match="Check that FastAPI is running"):
            client.health()
    finally:
        client.close()


def test_client_reports_timeout_errors():
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    client = make_client(handler)
    try:
        with pytest.raises(ApiClientError, match="timed out"):
            client.health()
    finally:
        client.close()


def test_client_rejects_invalid_course_payload():
    client = make_client(lambda _request: httpx.Response(200, json={"unexpected": []}))
    try:
        with pytest.raises(ApiClientError, match="invalid course list"):
            client.get_courses()
    finally:
        client.close()

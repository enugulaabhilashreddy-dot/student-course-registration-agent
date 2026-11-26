"""Streamlit UI integration tests with an in-memory fake API client."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.ui.api_client import ApiClientError

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


class FakeAgentApiClient:
    """Record calls and simulate the existing FastAPI response shapes."""

    def __init__(self):
        self.sent_messages = []
        self.messages_by_thread = {}
        self.raise_on_send = False

    def health(self):
        return {"status": "ok"}

    def send_message(self, thread_id, message):
        if self.raise_on_send:
            raise ApiClientError("Could not connect to the agent API. Check that FastAPI is running.")
        self.sent_messages.append((thread_id, message))
        transcript = self.messages_by_thread.setdefault(thread_id, [])
        transcript.extend(
            [
                {"role": "user", "content": message},
                {"role": "assistant", "content": "You are eligible. Please confirm registration."},
            ]
        )
        return {
            "thread_id": thread_id,
            "reply": "You are eligible. Please confirm registration.",
            "eligibility_result": {"eligible": True, "course_id": "C101"},
            "confirmation_status": "pending",
            "registration_status": "not_started",
        }

    def get_conversation(self, thread_id):
        transcript = self.messages_by_thread.get(thread_id)
        if transcript is None:
            return None
        return {
            "thread_id": thread_id,
            "messages": list(transcript),
            "eligibility_result": {"eligible": True, "course_id": "C101"},
            "confirmation_status": "pending",
            "registration_status": "not_started",
            "registration_result": None,
        }


@pytest.fixture
def fake_client(monkeypatch):
    """Replace the cached API client factory before the Streamlit script runs."""
    from app.ui import api_client
    from app import streamlit_app
    import streamlit as st

    client = FakeAgentApiClient()
    st.cache_resource.clear()
    streamlit_app._api_client.clear()
    monkeypatch.setattr(api_client.AgentApiClient, "from_environment", classmethod(lambda _cls: client))
    return client


def test_chat_uses_one_thread_id_across_submitted_messages(fake_client):
    app = AppTest.from_file(str(APP_PATH)).run()
    thread_id = app.session_state["active_thread_id"]

    app.chat_input[0].set_value("Am I eligible for C101 with 80%?").run()
    app.chat_input[0].set_value("Please confirm registration").run()

    assert [call[0] for call in fake_client.sent_messages] == [thread_id, thread_id]
    assert app.session_state["active_thread_id"] == thread_id
    assert any("Registration is waiting for your explicit confirmation" in item.value for item in app.info)
    assert any("Registration eligibility: eligible" in item.value for item in app.success)


def test_new_chat_creates_a_different_thread_and_keeps_previous_history(fake_client):
    app = AppTest.from_file(str(APP_PATH)).run()
    first_thread = app.session_state["active_thread_id"]
    app.chat_input[0].set_value("Tell me about C101").run()

    app.button(key="new_chat").click().run()
    second_thread = app.session_state["active_thread_id"]

    assert second_thread != first_thread
    assert first_thread in app.session_state["conversations"]
    assert app.session_state["conversations"][first_thread]["messages"]
    assert app.session_state["conversations"][second_thread]["messages"] == []


def test_new_chat_submits_message_under_the_new_thread_id(fake_client):
    app = AppTest.from_file(str(APP_PATH)).run()
    first_thread = app.session_state["active_thread_id"]

    app.chat_input[0].set_value("Tell me about C101").run()
    app.button(key="new_chat").click().run()
    second_thread = app.session_state["active_thread_id"]
    app.chat_input[0].set_value("Register me for C102").run()

    assert second_thread != first_thread
    assert fake_client.sent_messages[-1] == (second_thread, "Register me for C102")


def test_sidebar_can_reopen_a_previous_conversation(fake_client):
    app = AppTest.from_file(str(APP_PATH)).run()
    first_thread = app.session_state["active_thread_id"]
    app.chat_input[0].set_value("Tell me about C101").run()
    app.button(key="new_chat").click().run()

    app.button(key=f"conversation_{first_thread}").click().run()

    assert app.session_state["active_thread_id"] == first_thread
    assert [message["content"] for message in app.session_state["conversations"][first_thread]["messages"]] == [
        "Tell me about C101",
        "You are eligible. Please confirm registration.",
    ]


def test_api_failure_is_shown_and_user_message_remains_visible(fake_client):
    fake_client.raise_on_send = True
    app = AppTest.from_file(str(APP_PATH)).run()
    app.chat_input[0].set_value("Show available courses").run()

    assert fake_client.sent_messages == []
    assert any("Could not connect to the agent API" in item.value for item in app.error)
    assert any(item.value == "Show available courses" for item in app.markdown)

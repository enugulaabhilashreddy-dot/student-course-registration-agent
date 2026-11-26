"""Tests for conversation state checkpointing by stable thread ID."""

import pytest

from app.agent.graph import build_collection_graph, invoke_turn
from app.schemas.intents import IntentAction, MessageAnalysis
from app.schemas.student import StudentInformation


def make_extractor(responses):
    """Return a deterministic extractor keyed by the current user message."""
    return lambda message: StudentInformation.model_validate(responses.get(message, {}))


def make_graph():
    """Build a graph whose behavior is deterministic and has no real side effects."""
    return build_collection_graph(
        extractor=make_extractor(
            {
                "My name is Asha Rao": {"student_name": "Asha Rao"},
                "My score is 80": {"score": 80},
                "My name is Dev Shah": {"student_name": "Dev Shah"},
            }
        ),
        eligibility_checker=lambda course_id, score: {
            "course_id": course_id,
            "score": score,
            "minimum_score": 60,
            "eligible": True,
            "reason": "Test eligibility result.",
        },
        registrar=lambda **details: {"registration_id": "REG-TEST", **details},
        intent_classifier=lambda _message, _state: MessageAnalysis(
            actions=[IntentAction(
                kind="registration",
                course_references=[],
                list_scope=None,
                student_id=None,
                score=None,
            )],
            ambiguous=False,
        ),
    )


def test_same_thread_restores_fields_and_message_history():
    graph = make_graph()

    first = invoke_turn("My name is Asha Rao", graph=graph, thread_id="conversation-1")
    second = invoke_turn("My score is 80", graph=graph, thread_id="conversation-1")

    assert first["student_name"] == "Asha Rao"
    assert second["student_name"] == "Asha Rao"
    assert second["score"] == 80
    assert second["missing_fields"] == ["student_id", "course_id"]
    user_messages = [
        message.content
        for message in second["messages"]
        if getattr(message, "type", None) == "human"
    ]
    assert user_messages == ["My name is Asha Rao", "My score is 80"]


def test_distinct_thread_ids_keep_conversation_state_isolated():
    graph = make_graph()

    asha_state = invoke_turn("My name is Asha Rao", graph=graph, thread_id="asha-thread")
    dev_state = invoke_turn("My name is Dev Shah", graph=graph, thread_id="dev-thread")
    asha_resumed = invoke_turn("My score is 80", graph=graph, thread_id="asha-thread")

    assert asha_state["student_name"] == "Asha Rao"
    assert dev_state["student_name"] == "Dev Shah"
    assert dev_state["score"] is None
    assert asha_resumed["student_name"] == "Asha Rao"
    assert asha_resumed["score"] == 80
    assert all(
        message.content != "My name is Dev Shah"
        for message in asha_resumed["messages"]
    )


@pytest.mark.parametrize("thread_id", ["", "   "])
def test_checkpointed_invocation_rejects_missing_or_blank_thread_id(thread_id):
    graph = make_graph()

    with pytest.raises(ValueError, match="thread_id"):
        invoke_turn("Hello", graph=graph, thread_id=thread_id)


def test_checkpointed_invocation_rejects_caller_supplied_state():
    graph = make_graph()
    initial = invoke_turn("My name is Asha Rao", graph=graph, thread_id="conversation-1")

    with pytest.raises(ValueError, match="Do not pass state"):
        invoke_turn("My score is 80", initial, graph, thread_id="conversation-1")

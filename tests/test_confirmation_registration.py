"""Tests for explicit confirmation and registration safety gates."""

from app.agent.graph import build_collection_graph, invoke_turn
from app.agent.routing import classify_confirmation_message
from app.agent.state import apply_student_updates
from app.schemas.intents import IntentAction, MessageAnalysis
from app.schemas.student import StudentInformation
import pytest


DETAILS = {
    "student_name": "Asha Rao",
    "student_id": "S1001",
    "course_id": "C101",
    "score": 80,
}
ELIGIBLE_RESULT = {
    "course_id": "C101",
    "score": 80,
    "minimum_score": 60,
    "eligible": True,
    "reason": "Score meets the minimum.",
}


def make_extractor(responses):
    """Create a deterministic extraction function for graph tests."""
    return lambda message: StudentInformation.model_validate(responses.get(message, {}))


def make_registrar(calls):
    """Create a registration stub that records calls without writing JSON."""
    def registrar(**details):
        calls.append(details)
        return {
            "registration_id": "REG-TEST-1",
            **details,
        }

    return registrar


def registration_classifier(_message, _state):
    """Keep existing confirmation tests independent of the model endpoint."""
    return MessageAnalysis(
        actions=[IntentAction(
            kind="registration",
            course_references=[],
            list_scope=None,
            student_id=None,
            score=None,
        )],
        ambiguous=False,
    )


def full_details_graph(*, eligibility_checker=None, registrar=None):
    """Build a graph seeded with one complete message and injected side effects."""
    details = {"Register Asha for C101 with score 80": DETAILS}
    return build_collection_graph(
        extractor=make_extractor(details),
        eligibility_checker=eligibility_checker or (lambda course_id, score: ELIGIBLE_RESULT),
        registrar=registrar or (lambda **kwargs: {"registration_id": "REG-TEST-1", **kwargs}),
        intent_classifier=registration_classifier,
    )


def test_complete_eligible_details_request_explicit_confirmation_without_registering():
    registrar_calls = []
    graph = full_details_graph(registrar=make_registrar(registrar_calls))

    state = invoke_turn("Register Asha for C101 with score 80", graph=graph)

    assert state["eligibility_result"].eligible is True
    assert state["confirmation_status"] == "pending"
    assert state["confirmation_fingerprint"]
    assert state["registration_status"] == "not_started"
    assert registrar_calls == []
    prompt = state["messages"][-1].content
    assert "Asha Rao" in prompt
    assert "S1001" in prompt
    assert "C101" in prompt
    assert "80%" in prompt
    assert "CONFIRM REGISTRATION" in prompt


def test_exact_confirmation_registers_once_after_fresh_eligibility_check():
    registrar_calls = []
    checker_calls = []

    def eligibility_checker(course_id, score):
        checker_calls.append((course_id, score))
        return ELIGIBLE_RESULT

    graph = full_details_graph(
        eligibility_checker=eligibility_checker,
        registrar=make_registrar(registrar_calls),
    )
    pending = invoke_turn("Register Asha for C101 with score 80", graph=graph)
    registered = invoke_turn("CONFIRM REGISTRATION!", pending, graph)

    assert checker_calls == [("C101", 80), ("C101", 80)]
    assert len(registrar_calls) == 1
    assert registrar_calls[0] == DETAILS
    assert registered["registration_status"] == "registered"
    assert registered["registration_result"].registration_id == "REG-TEST-1"
    assert registered["confirmation_status"] == "confirmed"
    assert "Registration successful" in registered["messages"][-1].content


def test_confirmation_without_a_pending_eligible_request_does_not_register():
    registrar_calls = []
    graph = full_details_graph(registrar=make_registrar(registrar_calls))

    state = invoke_turn("CONFIRM REGISTRATION", graph=graph)

    assert registrar_calls == []
    assert state["registration_status"] == "not_started"
    assert state["confirmation_status"] == "not_requested"
    assert "no pending confirmation" in state["messages"][-1].content.lower()


def test_ineligible_details_never_request_or_execute_registration():
    registrar_calls = []
    ineligible_result = {
        **ELIGIBLE_RESULT,
        "eligible": False,
        "reason": "Score is below the minimum.",
    }
    graph = full_details_graph(
        eligibility_checker=lambda course_id, score: ineligible_result,
        registrar=make_registrar(registrar_calls),
    )

    state = invoke_turn("Register Asha for C101 with score 80", graph=graph)
    confirmed = invoke_turn("CONFIRM REGISTRATION", state, graph)

    assert registrar_calls == []
    assert state["confirmation_status"] == "not_requested"
    assert confirmed["registration_status"] == "not_started"


@pytest.mark.parametrize("reply", ["yes", "okay", "fine", "sure"])
def test_ambiguous_reply_is_not_confirmation(reply):
    registrar_calls = []
    graph = full_details_graph(registrar=make_registrar(registrar_calls))
    pending = invoke_turn("Register Asha for C101 with score 80", graph=graph)

    updated = invoke_turn(reply, pending, graph)

    assert registrar_calls == []
    assert updated["registration_status"] == "not_started"
    assert "CONFIRM REGISTRATION" in updated["messages"][-1].content


@pytest.mark.parametrize(
    "reply",
    [
        "Yes, I confirm my registration.",
        "Please confirm the registration details.",
        "Please register me.",
        "Go ahead and register me!",
        "I authorize registration.",
    ],
)
def test_clear_natural_language_confirmation_variations_are_recognized(reply):
    assert classify_confirmation_message(reply) == "confirm"


@pytest.mark.parametrize(
    "reply",
    [
        "Please cancel my registration.",
        "No, cancel my registration.",
        "I decline registration.",
        "No, I do not want to register.",
        "I don't wish to register.",
    ],
)
def test_clear_natural_language_decline_variations_are_recognized(reply):
    assert classify_confirmation_message(reply) == "decline"


def test_explicit_decline_does_not_register():
    registrar_calls = []
    graph = full_details_graph(registrar=make_registrar(registrar_calls))
    pending = invoke_turn("Register Asha for C101 with score 80", graph=graph)

    declined = invoke_turn("CANCEL REGISTRATION", pending, graph)

    assert registrar_calls == []
    assert declined["confirmation_status"] == "declined"
    assert declined["confirmation_fingerprint"] is None
    assert declined["registration_status"] == "not_started"


def test_student_correction_clears_confirmation_and_old_fingerprint():
    registrar_calls = []
    graph = full_details_graph(registrar=make_registrar(registrar_calls))
    pending = invoke_turn("Register Asha for C101 with score 80", graph=graph)
    old_fingerprint = pending["confirmation_fingerprint"]

    corrected = apply_student_updates(pending, {"score": 85})
    attempted = invoke_turn("CONFIRM REGISTRATION", corrected, graph)

    assert attempted["score"] == 85
    assert corrected["confirmation_status"] == "not_requested"
    assert corrected["confirmation_fingerprint"] is None
    assert old_fingerprint != corrected["confirmation_fingerprint"]
    assert registrar_calls == []


def test_mismatched_fingerprint_blocks_registration_even_if_status_is_pending():
    registrar_calls = []
    graph = full_details_graph(registrar=make_registrar(registrar_calls))
    pending = invoke_turn("Register Asha for C101 with score 80", graph=graph)
    pending["score"] = 85  # Simulate stale or corrupted state bypassing the update helper.

    result = invoke_turn("CONFIRM REGISTRATION", pending, graph)

    assert registrar_calls == []
    assert result["registration_status"] == "not_started"
    assert result["confirmation_status"] == "not_requested"
    assert "details have changed" in result["messages"][-1].content.lower()


def test_fresh_eligibility_recheck_blocks_registration_if_catalog_result_changes():
    registrar_calls = []
    eligibility_results = [ELIGIBLE_RESULT, {
        **ELIGIBLE_RESULT,
        "eligible": False,
        "reason": "The course threshold has changed.",
    }]

    def eligibility_checker(course_id, score):
        return eligibility_results.pop(0)

    graph = full_details_graph(
        eligibility_checker=eligibility_checker,
        registrar=make_registrar(registrar_calls),
    )
    pending = invoke_turn("Register Asha for C101 with score 80", graph=graph)
    result = invoke_turn("CONFIRM REGISTRATION", pending, graph)

    assert registrar_calls == []
    assert result["eligibility_result"].eligible is False
    assert result["confirmation_status"] == "not_requested"
    assert result["registration_status"] == "not_started"


def test_completed_registration_cannot_be_repeated():
    registrar_calls = []
    graph = full_details_graph(registrar=make_registrar(registrar_calls))
    pending = invoke_turn("Register Asha for C101 with score 80", graph=graph)
    registered = invoke_turn("CONFIRM REGISTRATION", pending, graph)

    repeated = invoke_turn("CONFIRM REGISTRATION", registered, graph)

    assert len(registrar_calls) == 1
    assert repeated["registration_status"] == "registered"
    assert "already been completed" in repeated["messages"][-1].content


def test_registration_failure_does_not_mark_registration_complete():
    def failing_registrar(**details):
        raise OSError("simulated storage failure")

    graph = full_details_graph(registrar=failing_registrar)
    pending = invoke_turn("Register Asha for C101 with score 80", graph=graph)

    result = invoke_turn("CONFIRM REGISTRATION", pending, graph)

    assert result["registration_status"] == "failed"
    assert result["registration_result"] is None
    assert "could not be completed" in result["messages"][-1].content

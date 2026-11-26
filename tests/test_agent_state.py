"""Tests for state initialization and safe student-field updates."""

import pytest
from langchain_core.messages import HumanMessage
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from app.agent.state import apply_student_updates, create_initial_state
from app.schemas.student import StudentInformation
from app.schemas.tool_results import EligibilityResult


def test_initial_state_has_defaults_for_all_workflow_fields():
    state = create_initial_state()

    assert state["messages"] == []
    assert state["student_name"] is None
    assert state["student_id"] is None
    assert state["course_id"] is None
    assert state["score"] is None
    assert state["missing_fields"] == ["student_name", "student_id", "course_id", "score"]
    assert state["eligibility_result"] is None
    assert state["validation_errors"] == []
    assert state["confirmation_status"] == "not_requested"
    assert state["registration_status"] == "not_started"
    assert state["registration_result"] is None


def test_partial_update_sets_only_provided_fields():
    state = create_initial_state()

    updated = apply_student_updates(state, {"student_name": "Asha Rao", "score": 80})

    assert updated["student_name"] == "Asha Rao"
    assert updated["score"] == 80
    assert updated["student_id"] is None
    assert updated["course_id"] is None
    assert updated["missing_fields"] == ["student_id", "course_id"]
    assert state["student_name"] is None


def test_none_updates_preserve_values_from_previous_turns():
    state = apply_student_updates(
        create_initial_state(),
        {"student_name": "Asha Rao", "student_id": "S1001", "score": 80},
    )

    updated = apply_student_updates(
        state,
        StudentInformation(student_name=None, student_id=None, score=None),
    )

    assert updated["student_name"] == "Asha Rao"
    assert updated["student_id"] == "S1001"
    assert updated["score"] == 80
    assert updated["missing_fields"] == ["course_id"]


def test_correction_replaces_a_previously_collected_value():
    state = apply_student_updates(create_initial_state(), {"score": 80})

    corrected = apply_student_updates(state, {"score": 85})

    assert corrected["score"] == 85
    assert state["score"] == 80


def test_changed_student_value_invalidates_eligibility_and_confirmation():
    state = apply_student_updates(
        create_initial_state(),
        {"student_name": "Asha Rao", "student_id": "S1001", "course_id": "C101", "score": 80},
    )
    state["confirmation_status"] = "confirmed"
    state["validation_errors"] = ["example"]
    state["eligibility_result"] = EligibilityResult(
        course_id="C101",
        score=80,
        minimum_score=60,
        eligible=True,
        reason="Eligible.",
    )

    updated = apply_student_updates(state, {"score": 85})

    assert updated["student_name"] == "Asha Rao"
    assert updated["student_id"] == "S1001"
    assert updated["course_id"] == "C101"
    assert updated["score"] == 85
    assert updated["confirmation_status"] == "not_requested"
    assert updated["confirmation_fingerprint"] is None
    assert updated["eligibility_result"] is None
    assert updated["validation_errors"] == []


@pytest.mark.parametrize(
    ("field_name", "initial_value", "corrected_value"),
    [
        ("student_name", "Asha Rao", "Asha Singh"),
        ("student_id", "S1001", "S1002"),
        ("course_id", "C101", "C102"),
        ("score", 80, 85),
    ],
)
def test_each_changed_student_field_invalidates_derived_state(field_name, initial_value, corrected_value):
    state = create_initial_state()
    state.update({
        "student_name": "Asha Rao",
        "student_id": "S1001",
        "course_id": "C101",
        "score": 80,
        "confirmation_status": "confirmed",
        "validation_errors": ["old"],
        "eligibility_result": EligibilityResult(
            course_id="C101",
            score=80,
            minimum_score=60,
            eligible=True,
            reason="Eligible.",
        ),
    })
    state[field_name] = initial_value

    updated = apply_student_updates(state, {field_name: corrected_value})

    assert updated[field_name] == corrected_value
    assert updated["eligibility_result"] is None
    assert updated["validation_errors"] == []
    assert updated["confirmation_status"] == "not_requested"


def test_same_information_does_not_invalidate_eligibility_or_confirmation():
    state = create_initial_state()
    state.update({
        "student_name": "Asha Rao",
        "student_id": "S1001",
        "course_id": "C101",
        "score": 80,
        "confirmation_status": "confirmed",
        "eligibility_result": EligibilityResult(
            course_id="C101",
            score=80,
            minimum_score=60,
            eligible=True,
            reason="Eligible.",
        ),
    })

    updated = apply_student_updates(
        state,
        {"student_name": "Asha Rao", "student_id": "s1001", "course_id": "c101", "score": 80.0},
    )

    assert updated["student_id"] == "S1001"
    assert updated["course_id"] == "C101"
    assert updated["eligibility_result"] is state["eligibility_result"]
    assert updated["confirmation_status"] == "confirmed"


def test_multiple_corrections_invalidate_once_and_update_all_values():
    state = create_initial_state()
    state.update({"student_name": "Asha Rao", "student_id": "S1001", "course_id": "C101", "score": 80})
    state["confirmation_status"] = "confirmed"

    updated = apply_student_updates(
        state,
        {"student_name": "Asha Singh", "course_id": "C103", "score": 85},
    )

    assert updated["student_name"] == "Asha Singh"
    assert updated["student_id"] == "S1001"
    assert updated["course_id"] == "C103"
    assert updated["score"] == 85
    assert updated["eligibility_result"] is None
    assert updated["confirmation_status"] == "not_requested"


def test_invalid_update_fails_without_mutating_existing_state():
    state = apply_student_updates(create_initial_state(), {"student_name": "Asha Rao"})

    with pytest.raises(ValidationError):
        apply_student_updates(state, {"score": 150})

    assert state["student_name"] == "Asha Rao"
    assert state["score"] is None


def test_message_reducer_appends_messages():
    first = HumanMessage(content="Register me for C101")
    second = HumanMessage(content="My score is 80")

    messages = add_messages([first], [second])

    assert [message.content for message in messages] == [first.content, second.content]

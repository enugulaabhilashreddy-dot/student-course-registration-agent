"""Tests for the Phase 6 multi-turn collection graph."""

from app.agent.graph import build_collection_graph as _build_collection_graph, invoke_turn
from app.schemas.intents import IntentAction, MessageAnalysis
from app.schemas.student import StudentInformation
from app.schemas.tool_results import EligibilityResult


def make_extractor(responses):
    """Return a deterministic extractor keyed by input message."""
    def extractor(message):
        return StudentInformation.model_validate(responses.get(message, {}))

    return extractor


def registration_classifier(_message, _state):
    """Route legacy workflow tests through registration without external model calls."""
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


def build_collection_graph(*args, **kwargs):
    """Build a graph with the same injected registration intent for each turn."""
    kwargs["intent_classifier"] = registration_classifier
    return _build_collection_graph(*args, **kwargs)


def last_assistant_text(state):
    return state["messages"][-1].content


def test_name_then_score_then_student_id_preserves_prior_fields():
    graph = build_collection_graph(
        make_extractor(
            {
                "My name is Asha Rao": {"student_name": "Asha Rao"},
                "My score is 80%": {"score": 80},
                "My student ID is S1001": {"student_id": "S1001"},
            }
        )
    )

    first = invoke_turn("My name is Asha Rao", graph=graph)
    assert first["student_name"] == "Asha Rao"
    assert first["missing_fields"] == ["student_id", "course_id", "score"]
    assert "student ID" in last_assistant_text(first)

    second = invoke_turn("My score is 80%", first, graph)
    assert second["student_name"] == "Asha Rao"
    assert second["score"] == 80
    assert second["missing_fields"] == ["student_id", "course_id"]
    assert "student ID" in last_assistant_text(second)

    third = invoke_turn("My student ID is S1001", second, graph)
    assert third["student_name"] == "Asha Rao"
    assert third["student_id"] == "S1001"
    assert third["score"] == 80
    assert third["missing_fields"] == ["course_id"]
    assert "course ID" in last_assistant_text(third)


def test_course_first_then_name_and_id_retains_course():
    graph = build_collection_graph(
        make_extractor(
            {
                "Register me for C101": {"course_id": "C101"},
                "Asha Rao, student ID S1001, score 80": {
                    "student_name": "Asha Rao",
                    "student_id": "S1001",
                    "score": 80,
                },
            }
        )
    )

    first = invoke_turn("Register me for C101", graph=graph)
    assert first["course_id"] == "C101"
    assert "name" in last_assistant_text(first).lower()

    second = invoke_turn("Asha Rao, student ID S1001, score 80", first, graph)
    assert second["course_id"] == "C101"
    assert second["student_name"] == "Asha Rao"
    assert second["student_id"] == "S1001"
    assert second["score"] == 80
    assert second["missing_fields"] == []
    assert "eligible" in last_assistant_text(second)
    assert second["eligibility_result"].score == 80


def test_several_fields_in_one_message_routes_to_ready():
    graph = build_collection_graph(
        make_extractor(
            {
                "Register Asha Rao S1001 for C101; score 80": {
                    "student_name": "Asha Rao",
                    "student_id": "S1001",
                    "course_id": "C101",
                    "score": 80,
                }
            }
        )
    )

    result = invoke_turn("Register Asha Rao S1001 for C101; score 80", graph=graph)

    assert result["missing_fields"] == []
    assert "eligible" in last_assistant_text(result)
    assert result["eligibility_result"].course_id == "C101"
    assert len(result["messages"]) == 2


def test_message_with_no_usable_field_asks_only_for_a_missing_field():
    graph = build_collection_graph(make_extractor({"Continue": {}}))

    result = invoke_turn("Continue", graph=graph)

    assert result["student_name"] is None
    assert result["missing_fields"] == ["student_name", "student_id", "course_id", "score"]
    assert last_assistant_text(result) == "What is your full name?"


def test_extraction_none_does_not_erase_previously_collected_fields():
    graph = build_collection_graph(
        make_extractor(
            {
                "My name is Asha Rao": {"student_name": "Asha Rao"},
                "Thanks": {"student_name": None, "score": None},
            }
        )
    )

    first = invoke_turn("My name is Asha Rao", graph=graph)
    second = invoke_turn("Thanks", first, graph)

    assert second["student_name"] == "Asha Rao"
    assert second["missing_fields"] == ["student_id", "course_id", "score"]


def test_messages_accumulate_across_turns_in_order():
    graph = build_collection_graph(make_extractor({"First message": {}, "Again": {}}))

    first = invoke_turn("First message", graph=graph)
    second = invoke_turn("Again", first, graph)

    contents = [message.content for message in second["messages"]]
    assert contents == ["First message", "What is your full name?", "Again", "What is your full name?"]


def test_extraction_error_keeps_collected_fields_and_asks_to_rephrase():
    def failing_extractor(message):
        raise RuntimeError("synthetic extraction failure")

    graph = build_collection_graph(failing_extractor)
    state = invoke_turn("My name is Asha Rao", graph=build_collection_graph(make_extractor({"My name is Asha Rao": {"student_name": "Asha Rao"}})))

    result = invoke_turn("Please continue", state, graph)

    assert result["student_name"] == "Asha Rao"
    assert result["validation_errors"]
    assert "rephrase" in last_assistant_text(result)


def test_corrected_score_invalidates_and_revalidates_prior_eligibility():
    checker_calls = []

    def eligibility_checker(course_id, score):
        checker_calls.append((course_id, score))
        return {
            "course_id": course_id,
            "score": score,
            "minimum_score": 60,
            "eligible": True,
            "reason": "Eligible.",
        }

    graph = build_collection_graph(
        make_extractor(
            {
                "Register Asha Rao S1001 for C101 with 80": {
                    "student_name": "Asha Rao",
                    "student_id": "S1001",
                    "course_id": "C101",
                    "score": 80,
                },
                "Actually, my score is 85": {"score": 85},
            }
        ),
        eligibility_checker,
    )

    first = invoke_turn("Register Asha Rao S1001 for C101 with 80", graph=graph)
    assert first["eligibility_result"].score == 80
    first["confirmation_status"] = "confirmed"

    corrected = invoke_turn("Actually, my score is 85", first, graph)

    assert checker_calls == [("C101", 80), ("C101", 85)]
    assert corrected["score"] == 85
    assert corrected["eligibility_result"].score == 85
    assert corrected["confirmation_status"] == "pending"


def test_same_information_preserves_confirmation_but_refreshes_eligibility():
    checker_calls = []

    def eligibility_checker(course_id, score):
        checker_calls.append((course_id, score))
        return {
            "course_id": course_id,
            "score": score,
            "minimum_score": 60,
            "eligible": True,
            "reason": "Eligible.",
        }

    full_details = {
        "student_name": "Asha Rao",
        "student_id": "S1001",
        "course_id": "C101",
        "score": 80,
    }
    graph = build_collection_graph(make_extractor({"First": full_details, "Repeat": full_details}), eligibility_checker)

    first = invoke_turn("First", graph=graph)
    repeated = invoke_turn("Repeat", first, graph)

    assert checker_calls == [("C101", 80), ("C101", 80)]
    assert repeated["eligibility_result"].score == 80
    assert repeated["confirmation_status"] == "pending"


def test_invalid_corrected_score_clears_stale_eligibility_and_confirmation():
    initial_details = {
        "student_name": "Asha Rao",
        "student_id": "S1001",
        "course_id": "C101",
        "score": 80,
    }
    graph = build_collection_graph(
        make_extractor({
            "Initial": initial_details,
            "My score is 150%": {"score": 150},
        })
    )
    state = invoke_turn("Initial", graph=graph)
    state["confirmation_status"] = "confirmed"

    updated = invoke_turn("My score is 150%", state, graph)

    assert updated["score"] == 80
    assert updated["eligibility_result"] is None
    assert updated["confirmation_status"] == "not_requested"
    assert updated["validation_errors"]
    assert "rephrase" in last_assistant_text(updated)


def test_correcting_multiple_fields_revalidates_using_all_current_values():
    calls = []

    def eligibility_checker(course_id, score):
        calls.append((course_id, score))
        return {
            "course_id": course_id,
            "score": score,
            "minimum_score": 70 if course_id == "C103" else 60,
            "eligible": score >= (70 if course_id == "C103" else 60),
            "reason": "Eligible." if score >= 70 else "Below threshold.",
        }

    graph = build_collection_graph(
        make_extractor(
            {
                "Initial": {
                    "student_name": "Asha Rao",
                    "student_id": "S1001",
                    "course_id": "C101",
                    "score": 80,
                },
                "I am Asha Singh, choosing C103, score 65": {
                    "student_name": "Asha Singh",
                    "course_id": "C103",
                    "score": 65,
                },
            }
        ),
        eligibility_checker,
    )

    first = invoke_turn("Initial", graph=graph)
    updated = invoke_turn("I am Asha Singh, choosing C103, score 65", first, graph)

    assert updated["student_name"] == "Asha Singh"
    assert updated["student_id"] == "S1001"
    assert updated["course_id"] == "C103"
    assert updated["score"] == 65
    assert calls == [("C101", 80), ("C103", 65)]
    assert updated["eligibility_result"].eligible is False
